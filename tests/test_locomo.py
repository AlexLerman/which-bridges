"""LoCoMo: dates, turns, the pool, the RAG ranking and the turn measures, on made-up conversations."""

import json
from datetime import date

import pytest

from which_bridges import locomo, loop
from which_bridges.cli import main
from which_bridges.data import read_rows
from which_bridges.dates import resolve, session_date
from which_bridges.pool import Pool


def conversation(a: str, b: str, place: str) -> dict:
    def says(s, i, who, text, **k):
        return {"speaker": who, "dia_id": f"D{s}:{i}", "text": text, **k}

    return {
        "conversation": {
            "speaker_a": a,
            "speaker_b": b,
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_2_date_time": "4:04 pm on 20 July, 2023",
            "session_1": [
                says(1, 1, a, f"I moved to {place} yesterday. It is quiet here."),
                says(1, 2, b, "How nice! Do you like the new house?", blip_caption="a red house"),
            ],
            "session_2": [
                says(2, 1, b, f"I painted the mill of {place} last week. "),
                says(2, 2, a, f"The mill is owned by my friend {b}lin. We met there. "),
            ],
            "session_3": [],
        },
        "qa": [
            {
                "question": f"Who owns the mill in the town {a} moved to?",
                "answer": f"{b}lin",
                "category": 1,
                "evidence": ["D1:1", "D2:2"],
            },
            {"question": f"When did {a} move?", "answer": "7 May 2023", "category": 2, "evidence": ["D1:1"]},
            {"question": "What did nobody say?", "answer": "", "category": 5, "evidence": ["D1:1"]},
            {"question": f"What did {b} paint?", "answer": "the mill", "category": 4, "evidence": []},
        ],
    }


DATA = [conversation("Verlo", "Osk", "Tarn"), conversation("Brune", "Gant", "Calder")]


@pytest.mark.parametrize(
    "text, want",
    [
        ("I went yesterday.", "I went yesterday, 7 May 2023."),
        ("Last weekend I ran", "Last weekend, 6-7 May 2023, I ran"),
        ("two weeks ago we met", "two weeks ago, the week of 24 April 2023, we met"),
        ("last Fri was fun", "last Fri, 5 May 2023, was fun"),
        ("next Tuesday!", "next Tuesday, 9 May 2023!"),
        ("in 9 months", "in 9 months, February 2024"),
        ("a few years ago", "a few years ago, as of 8 May 2023"),
        ("It feels like yesterday", "It feels like yesterday"),
        ("nothing dated", "nothing dated"),
    ],
)
def test_relative_dates(text, want):
    assert session_date("1:56 pm on 8 May, 2023") == date(2023, 5, 8)  # a Monday
    assert resolve(text, date(2023, 5, 8)) == want


def test_an_event_finds_its_turns():
    text, spans = locomo.session_text(DATA[0]["conversation"], 1)
    assert text.endswith("Osk: How nice! Do you like the new house? [shares a red house]")
    assert locomo.turns_of(" It is quiet here.\nOsk: How nice!", text, spans) == ["D1:1", "D1:2"]
    assert locomo.turns_of("Conversation between Verlo", text, spans) == []
    assert locomo.turns_of("quiet is it here", text, spans) == ["D1:1"]  # not found as text: half its words


def test_turns_count_only_in_their_own_conversation():
    m = locomo.turn_measures(
        locomo.own([(1, ["D1:1"]), (0, ["D1:1"]), (0, ["D2:2", "D2:1"])], 0), [["D1:1"]], 9, {"D1:1", "D2:2"}
    )
    assert m["R@5"] == 1 and m["every@600"] == 0 and m["tokens@600"] == 9
    assert locomo.turn_measures(locomo.own([(1, ["D1:1"])], 0), [], 0, {"D1:1"})["R@5"] == 0


def test_the_published_protocols_rank_one_conversations_turns_and_sessions():
    units = [(["D1:1", "D1:2"], [1]), (["D1:2"], [1]), (["D2:1"], [2]), ([], []), (["D3:4"], [3])]
    m = locomo.protocol_measures(units, {"D1:2", "D3:4"})
    assert m["turns@5"] == 1 and m["sessions@2"] == 0.5 and m["sessions@5"] == 1 and m["units_all@10"] == 1
    assert locomo.protocol_measures(units[:3], {"D1:2", "D3:4"})["units@10"] == 0.5
    pool = Pool({"ids": [0] * 4, "off": [0, 1, 2, 3, 4], "passage": [0, 0, 1, 1]})
    assert locomo.passage_sessions(pool, {0: [0, []], 1: [0, ["D2:1"]], 2: [0, []], 3: [0, []]}) == {0: 2}


def test_from_the_file_to_the_table(tmp_path, models, capsys):
    d, base = tmp_path, str(models["base"])
    (d / "locomo10.json").write_text(json.dumps(DATA))
    main(
        [
            "pools",
            "locomo",
            "--model",
            base,
            "--out",
            str(d / "pools"),
            "--benchmarks",
            str(d),
            "--expect",
            str(d / "none.json"),
        ]
    )
    p = d / "pools/locomo"
    gold, turns = read_rows(p / "gold.jsonl"), json.loads((p / "event_turns.json").read_text())
    pool = Pool(p / "pool.npz")
    assert (
        [r["id"] for r in gold if r["type"] == "multi-hop"]
        and len(gold) == 4
        and pool.passage.max() == 3
        and len(turns) == pool.E
    )
    for r in gold:
        ci = int(r["id"][1])
        assert r["hops"] == len(r["chain"]) == (2 if r["type"] == "multi-hop" else 1)
        assert all(
            turns[str(e)][0] == ci and set(turns[str(e)][1]) & set(r["turns"]) for ev in r["ev_gold"] for e in ev
        )
    run = [
        "run",
        "--pool",
        str(p / "pool.npz"),
        "--questions",
        str(p / "gold.jsonl"),
        "--model",
        base,
        "--round0-top",
        "4",
    ]
    saved = d / "judged.jsonl"  # a stand-in judge replaces the replayed logits
    saved.write_text("")
    replay, loop.replay_judge = loop.replay_judge, lambda path: lambda q: lambda events: [float(e % 7) for e in events]
    try:
        main([*run, "--judge-from", str(saved), "--out", str(d / "sag2.jsonl")])
        main(
            [
                *run,
                "--judge-from",
                str(saved),
                "--dedup",
                "--live-units",
                "--seed-neighbors",
                "1",
                "--out",
                str(d / "full.jsonl"),
            ]
        )
    finally:
        loop.replay_judge = replay
    main(
        [
            "locomo-rag",
            "--pool-dir",
            str(p),
            "--benchmarks",
            str(d),
            "--model",
            base,
            "--embedder",
            str(models["embedder"]),
            "--reranker",
            str(models["reranker"]),
            "--out",
            str(d / "rag.json"),
        ]
    )
    rag = json.loads((d / "rag.json").read_text())
    assert set(rag["ranking"]) == {r["id"] for r in gold} and all(
        sorted(v) == list(range(len(rag["chunks"]))) for v in rag["ranking"].values()
    )
    assert {t for ci, ts, _ in rag["chunks"] if ci == 1 for t in ts} == {"D1:1", "D1:2", "D2:1", "D2:2"}
    capsys.readouterr()
    main(
        [
            "locomo",
            "--pool-dir",
            str(p),
            "--sag2",
            str(d / "sag2.jsonl"),
            "--full",
            str(d / "full.jsonl"),
            "--rag",
            str(d / "rag.json"),
            "--save",
            str(d / "m.json.gz"),
        ]
    )
    new = capsys.readouterr().out
    main(["locomo", "--saved", str(d / "m.json.gz")])
    assert new == capsys.readouterr().out
    assert "| Hybrid RAG + reranker | " in new and "multi-hop (2 questions)" in new and "Published protocols" in new
