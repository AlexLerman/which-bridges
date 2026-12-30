"""RAG chunks, the reader's prompts and string match, and the blind grading round."""

import json

import numpy as np
import pytest

from which_bridges import answer_judge as aj
from which_bridges.cli import main
from which_bridges.rag import BM25, Chunk, fuse, pick, sentence_chunks
from which_bridges.reader import prompt, string_match

QS = [
    {"id": f"q{i}", "question": f"question {i}?", "answer": f"gold {i}", "aliases": [f"alias {i}"], "hops": 2 + i % 3}
    for i in range(40)
]


def test_chunks_bm25_and_fusion():
    def n(s):
        return len(s.split())

    c = sentence_chunks(
        ["One two three. Four five six. Seven eight nine. Yes.", "Other text here now."], n, min_tokens=3
    )
    assert [(x.text, x.passage) for x in c] == [
        ("One two three. Four five six.", 0),
        ("Seven eight nine. Yes.", 0),
        ("Other text here now.", 1),
    ]
    sc = BM25([x.text for x in c]).scores("other seven")
    assert sc[0] == 0 and sc[1] > 0 and sc[2] > 0
    f = fuse([np.array([3.0, 2.0, 1.0]), np.array([1.0, 3.0, 2.0])])
    assert f[1] == pytest.approx(1 / 62 + 1 / 61) and np.argmax(f) == 1
    chunks = [Chunk("", p) for p in (0, 0, 0, 1, 1)]
    assert pick(chunks, [2, 4, 0], top=1) == [1, 2] and pick(chunks, [3], top=1) == [3, 4]
    assert pick(chunks, [2, 4, 0], 2, 0) == [2, 4]


def test_prompts_and_string_match(tokenizer):
    ours, rag = prompt(tokenizer, "[Mill] text", "Who?", True), prompt(tokenizer, "[Mill] text", "Who?", False)
    assert "Excerpts:\n\n[Mill] text<|im_end|>\n<|im_start|>user\nWho?<|im_end|>" in ours
    assert "You are a helpful assistant.<|im_end|>" in rag and "[Mill] text\n\nQuestion: Who?<|im_end|>" in rag
    assert ours.endswith("<think>\n\n</think>\n\n") and prompt(tokenizer, "", "", True, thinking=True).endswith(
        "<think>\n"
    )
    assert string_match("It was the River Osk.", ["river osk"]) and not string_match("Osk", ["river osk"])


def files(tmp_path):
    (tmp_path / "gold.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QS))
    for name, wrong in (("good", 4), ("bad", 20)):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(
                json.dumps({"id": q["id"], "prediction": "nonsense" if i < wrong else q["answer"]}) + "\n"
                for i, q in enumerate(QS)
            )
        )
    return [f"good={tmp_path}/good.jsonl", f"bad={tmp_path}/bad.jsonl"]


def reply(folder, spoil=0):
    """A judge that grades by exact match (and calls the first `spoil` items the opposite)."""
    e = json.loads((folder / "key.json").read_text())
    codes = ["C" if x["answer"] == x["gold"].split(" (also")[0] else "W" for x in e]
    codes = [{"C": "W", "W": "C"}[c] if i < spoil else c for i, c in enumerate(codes)]
    (folder / "reply.txt").write_text(
        "Here you are\n"
        + "\n".join(f"B{b // 10 + 1:03d}: {' '.join(codes[b : b + 10])}" for b in range(0, len(codes), 10))
    )
    return f"{folder}={folder}/reply.txt"


def test_a_graded_round_in_two_parts(tmp_path, capsys):
    runs = files(tmp_path)
    parts = []
    for k in (1, 2):
        main(
            [
                "grade-export",
                *runs,
                "--questions",
                f"{tmp_path}/gold.jsonl",
                "--out",
                f"{tmp_path}/part{k}",
                "--part",
                f"{k}/2",
                "--repeats",
                "5",
            ]
        )
        text, key = (
            (tmp_path / f"part{k}/request.md").read_text(),
            json.loads((tmp_path / f"part{k}/key.json").read_text()),
        )
        assert (
            "good" not in text
            and "control" not in text
            and sum("control" in e for e in key) == 20
            and sum("second" in e for e in key) == 5
        )
        parts.append(reply(tmp_path / f"part{k}"))
    main(
        [
            "grade-import",
            *parts,
            "--questions",
            f"{tmp_path}/gold.jsonl",
            "--base",
            "bad",
            "--out",
            f"{tmp_path}/v.json",
        ]
    )
    v = json.loads((tmp_path / "v.json").read_text())
    assert (
        sum(x == "CORRECT" for x in v["good"].values()) == 36 and sum(x == "CORRECT" for x in v["bad"].values()) == 20
    )
    assert "| good | 40 | 90.0 |" in capsys.readouterr().out


def test_a_bad_reply_writes_nothing(tmp_path):
    runs = files(tmp_path)
    main(["grade-export", *runs, "--questions", f"{tmp_path}/gold.jsonl", "--out", f"{tmp_path}/a"])
    for spec in (reply(tmp_path / "a", spoil=60),):
        with pytest.raises(SystemExit):
            main(["grade-import", spec, "--questions", f"{tmp_path}/gold.jsonl", "--out", f"{tmp_path}/v.json"])
    reply(tmp_path / "a")
    text = (tmp_path / "a/reply.txt").read_text().splitlines()
    (tmp_path / "a/reply.txt").write_text("\n".join(text[:-3]))
    with pytest.raises(SystemExit):
        main(
            [
                "grade-import",
                f"{tmp_path}/a={tmp_path}/a/reply.txt",
                "--questions",
                f"{tmp_path}/gold.jsonl",
                "--out",
                f"{tmp_path}/v.json",
            ]
        )
    assert not (tmp_path / "v.json").exists()


def test_block_lines():
    ids = [f"m{i}" for i in range(13)]
    labels, problems = aj.parse("**B001**: C P W C C W P C C W\nB002: C C\nB009: C", ids)
    assert len(labels) == 10 and labels["m2"] == "WRONG" and len(problems) == 2


def test_the_first_thinking_token_is_greedy(models, monkeypatch):
    """The paper's runs sample from the second thinking token on: sampling the first too would shift every later
    draw."""
    import mlx_lm

    from which_bridges.reader import Reader

    model, tok = mlx_lm.load(str(models["base"]))
    r, seen = Reader(model, tok, max_tokens=2, think=5), []
    picker = r._picker
    monkeypatch.setattr(
        r,
        "_picker",
        lambda history: (lambda pick: lambda row: seen.append(list(history)) or pick(row))(picker(history)),
    )
    out = r.answer("[Mill] text", "Who?", True)
    assert len(seen) == out["thinking_tokens"] and all(seen)  # every sampled token already has one before it
