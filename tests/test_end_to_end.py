"""Every command on tiny random models and a made-up benchmark, from the raw files to the graded answers."""

import json
import random

import mlx.core as mx
import numpy as np
import pytest

from which_bridges.cli import main
from which_bridges.data import read_rows

NAMES = ["Verlo", "Tarn", "Osk", "Brune", "Calder", "Dorne", "Elsin", "Farrow", "Gant", "Hale", "Irden", "Joss"]


def musique(n: int, seed: int, prefix: str) -> list[dict]:
    """Two-hop questions in MuSiQue's format: X was built by A; A was born in B."""
    rng, out = random.Random(seed), []
    for i in range(n):
        a, b, thing = f"{rng.choice(NAMES)}{prefix}{i}", f"{rng.choice(NAMES)}ville{prefix}{i}", f"mill{prefix}{i}"
        ps = [
            {
                "title": thing,
                "paragraph_text": f"The {thing} was built by {a}. It stands near a river and is open. "
                "Many people visit it every year.",
                "is_supporting": True,
            },
            {
                "title": a,
                "paragraph_text": f"{a} was born in {b}. The builder painted ships and sold them at the market.",
                "is_supporting": True,
            },
        ]
        ps += [
            {
                "title": f"Noise {prefix}{i} {k}",
                "paragraph_text": f"Nothing of note happened at place {prefix}{i}{k}. "
                f"The weather was calm and the {rng.choice(NAMES)} slept.",
                "is_supporting": False,
            }
            for k in range(4)
        ]
        out.append(
            {
                "id": f"2hop__{prefix}{i}",
                "question": f"Where was the builder of the {thing} born?",
                "answer": b,
                "answer_aliases": [],
                "paragraphs": ps,
                "question_decomposition": [
                    {"answer": a, "paragraph_support_idx": 0},
                    {"answer": b, "paragraph_support_idx": 1},
                ],
            }
        )
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory, models):
    d = tmp_path_factory.mktemp("work")
    (d / "bench").mkdir()
    (d / "bench/musique.json").write_text(json.dumps(musique(6, 0, "t")))
    train = musique(20, 1, "r")
    train[0]["paragraphs"].append(
        musique(6, 0, "t")[0]["paragraphs"][3]
    )  # a test distractor in a training question: left out
    (d / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in train))
    ids = [x["id"] for x in train]
    (d / "ids.json").write_text(json.dumps({"ids": ids, "val": ids[:5], "loop": ids[:15]}))
    main(
        [
            "pools",
            "musique",
            "musique_train",
            "--model",
            str(models["base"]),
            "--out",
            str(d / "pools"),
            "--benchmarks",
            str(d / "bench"),
            "--musique-train",
            str(d / "train.jsonl"),
            "--train-ids",
            str(d / "ids.json"),
            "--expect",
            str(d / "none.json"),
        ]
    )
    return d


def test_pools(built):
    gold = read_rows(built / "pools/musique/gold.jsonl")
    assert len(gold) == 6 and all(r["hops"] == 2 and all(r["ev_gold"]) for r in gold)
    passages = json.loads((built / "pools/musique_train/passages.json").read_text())
    assert len(passages) == 20 * 6  # the test distractor is gone


def test_every_command(built, models, capsys):
    d, base = built, str(models["base"])
    train, test = d / "pools/musique_train", d / "pools/musique"
    # the judge: two steps of training
    rng = random.Random(0)
    reads = [
        {
            "id": r["id"],
            "question": r["question"],
            "events": ev,
            "p": [0.9 if any(e in g for g in r["ev_gold"]) else 0.05 for e in ev],
            "chain": r["chain"],
            "ev_gold": r["ev_gold"],
            "val": r["val"],
        }
        for r in read_rows(train / "gold.jsonl")
        for ev in [sorted({*rng.sample(range(100), 6), *(e for g in r["ev_gold"] for e in g)})]
    ]
    (d / "reads.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reads))
    main(
        [
            "judge-train",
            "--reads",
            str(d / "reads.jsonl"),
            str(train / "pool.npz"),
            "--model",
            base,
            "--out",
            str(d / "judge"),
            "--max-steps",
            "2",
            "--grad-accum",
            "2",
            "--blocks",
            "4",
        ]
    )
    adapter = str(d / "judge/decision.safetensors")
    models_ = ["--model", base, "--judge", adapter, "--embedder", str(models["embedder"])]
    # training candidates -> a head
    run_train = [
        "run",
        "--pool",
        str(train / "pool.npz"),
        "--questions",
        str(train / "gold.jsonl"),
        *models_,
        "--embeddings",
        str(d / "emb_train"),
        "--only-ids",
        str(d / "ids.json"),
        "--dedup",
        "--round0-top",
        "8",
        "--dump-candidates",
        str(d / "cands"),
        "--out",
        str(d / "train.jsonl.loop"),
    ]
    main(run_train)
    main(run_train)  # resumes: nothing left to do
    assert len(read_rows(d / "train.jsonl.loop")) == 15
    for position in ("corpus", "passage"):
        main(
            [
                "fit",
                "--dump",
                str(d / "cands"),
                "--pool",
                str(train / "pool.npz"),
                "--position",
                position,
                "--C",
                "0.01",
                "--out",
                str(d / f"{position}.npz"),
            ]
        )
    main(
        [
            "check-groups",
            "--dump",
            str(d / "cands"),
            "--pool",
            str(train / "pool.npz"),
            "--C",
            "0.01",
            "--draws",
            "1",
            "--position",
            "passage",
        ]
    )
    main(
        [
            "check-models",
            "--dump",
            str(d / "cands"),
            "--pool",
            str(train / "pool.npz"),
            "--C",
            "0.01",
            "--out",
            str(d / "models.md"),
        ]
    )
    assert all(
        f"| {arm} | " in (d / "models.md").read_text()
        for arm in ("head", "6 signals fused", "boosted trees, small", "neural network")
    )
    main(["check-layout", "--dump", str(d / "cands"), "--pool", str(train / "pool.npz"), "--C", "0.01"])
    # the test loops
    common = [
        "run",
        "--pool",
        str(test / "pool.npz"),
        "--questions",
        str(test / "gold.jsonl"),
        *models_,
        "--embeddings",
        str(d / "emb"),
        "--round0-top",
        "8",
    ]
    main([*common, "--out", str(d / "sag2.jsonl")])
    main(
        [
            *common,
            "--head",
            str(d / "passage.npz"),
            "--dedup",
            "--live-units",
            "--seed-neighbors",
            "1",
            "--out",
            str(d / "full.jsonl"),
        ]
    )
    main([*common, "--head", str(d / "corpus.npz"), "--dedup", "--round0", "hybrid", "--out", str(d / "hybrid.jsonl")])
    main([*common, "--head", "fusion:6", "--dedup", "--out", str(d / "fusion.jsonl")])
    # the loop itself, replayed without the model
    main(
        [
            "run",
            "--pool",
            str(test / "pool.npz"),
            "--questions",
            str(test / "gold.jsonl"),
            "--model",
            base,
            "--judge-from",
            str(d / "sag2.jsonl"),
            "--round0-top",
            "8",
            "--out",
            str(d / "again.jsonl"),
        ]
    )

    def strip(f):
        return [{k: v for k, v in r.items() if k != "secs"} for r in read_rows(f)]

    assert strip(d / "again.jsonl") == strip(d / "sag2.jsonl")
    main([*common, "--shuffle-passages", "0", "--max-questions", "2", "--out", str(d / "shuffled.jsonl")])
    with pytest.raises(SystemExit):
        main([*common, "--out", str(d / "shuffled.jsonl")])  # half of it is in another order
    with pytest.raises(SystemExit):
        main(
            [*common, "--head", str(d / "corpus.npz"), "--out", str(d / "x.jsonl")]
        )  # a head without the duplicate rule
    main(
        [
            "run",
            "--pool",
            str(test / "pool_passages.npz"),
            "--questions",
            str(test / "gold_passages.jsonl"),
            "--model",
            base,
            "--judge",
            adapter,
            "--round0-top",
            "8",
            "--out",
            str(d / "passages.jsonl"),
        ]
    )
    pool = str(test / "pool.npz")
    main(["recall", f"full={d}/full.jsonl:{pool}", "--save", str(d / "saved")])
    main(
        [
            "compare",
            "--new",
            str(d / "saved/full.json.gz"),
            "--base",
            str(d / "sag2.jsonl"),
            "--base-pool",
            pool,
            "--out",
            str(d / "cmp.md"),
        ]
    )
    main(["budget", f"full={d}/saved/full.json.gz"])
    main(
        [
            "check-order",
            "--head",
            str(d / "full.jsonl"),
            "--base",
            str(d / "sag2.jsonl"),
            "--shuffled-head",
            str(d / "full.jsonl"),
            "--shuffled-base",
            str(d / "sag2.jsonl"),
            "--pool",
            pool,
        ]
    )
    main(
        [
            "share",
            "--base",
            str(d / "sag2.jsonl"),
            "--head",
            str(d / "full.jsonl"),
            "--fusion",
            str(d / "fusion.jsonl"),
            "--pool",
            pool,
        ]
    )
    main(["check-pool-order", str(test), "--found", f"{test}:{d}/full.jsonl:{d}/sag2.jsonl"])
    # what is read, and the answers
    main(["select", "--loop", str(d / "full.jsonl"), "--pool", pool, "--rule", "k5", "--out", str(d / "k5.json")])
    main(
        [
            "select",
            "--loop",
            str(d / "passages.jsonl"),
            "--pool",
            pool,
            "--unit-pool",
            str(test / "pool_passages.npz"),
            "--rule",
            "p5",
            "--out",
            str(d / "p5.json"),
        ]
    )
    main(
        [
            "select",
            "--loop",
            str(d / "full.jsonl"),
            "--pool",
            pool,
            "--rule",
            "bsel",
            "--budget-from",
            str(d / "p5.json"),
            "--out",
            str(d / "bsel.json"),
        ]
    )
    main(
        [
            "rag",
            "--pool-dir",
            str(test),
            "--model",
            base,
            "--embedder",
            str(models["embedder"]),
            "--reranker",
            str(models["reranker"]),
            "--out",
            str(d / "rag.json"),
            "--out-short",
            str(d / "rag4.json"),
        ]
    )
    long, short = (json.loads((d / f).read_text()) for f in ("rag.json", "rag4.json"))
    assert set(long) == set(short) and all(1 <= len(short[q].splitlines()) <= 4 for q in short)
    read = ["read", "--pool-dir", str(test), "--model", base, "--max-tokens", "4"]
    main([*read, "--selection", str(d / "k5.json"), "--out", str(d / "k5.jsonl")])
    main([*read, "--excerpts", str(d / "rag.json"), "--out", str(d / "rag.jsonl")])
    np.savez(
        d / "steer.npz",
        layers=np.array([1, 3]),
        **{f"vec_l{x}": np.ones(64, np.float32) for x in (1, 3)},
        **{f"scale_l{x}": np.array([5.0]) for x in (1, 3)},
    )
    main([*read, "--selection", str(d / "k5.json"), "--think", "6", "--out", str(d / "think.jsonl")])
    plain, thought = read_rows(d / "k5.jsonl"), read_rows(d / "think.jsonl")
    assert len(plain) == len(thought) == len(read_rows(d / "rag.jsonl")) == 6 and all(
        0 <= r["thinking_tokens"] <= 6 for r in thought
    )
    main(
        [
            "grade-export",
            f"k5={d}/k5.jsonl",
            f"rag={d}/rag.jsonl",
            "--questions",
            str(test / "gold.jsonl"),
            "--out",
            str(d / "round"),
        ]
    )
    assert "R@5" in capsys.readouterr().out


def test_greedy_answers_equal_mlx_lms(models):
    """The reader's own decoding against mlx_lm's."""
    import mlx_lm

    from which_bridges.reader import Reader, prompt

    model, tok = mlx_lm.load(str(models["base"]))
    reader = Reader(model, tok, max_tokens=8)
    got = reader.answer("[Mill] The old mill was built by Ann Verlo.", "Who built the mill?", True)
    text = prompt(tok, "[Mill] The old mill was built by Ann Verlo.", "Who built the mill?", True)
    want = [r.token for r in mlx_lm.stream_generate(model, tok, tok.encode(text), max_tokens=8)]
    assert got["prediction"] == tok.decode([t for t in want if t not in reader.eos]).strip()


def test_steering_adds_the_vector_only_while_on(models, tmp_path):
    import mlx_lm

    from which_bridges.reader import Steering

    model, _ = mlx_lm.load(str(models["base"]))
    from which_bridges.decision_mode import backbone_of

    bb, ids = backbone_of(model), mx.array([[5, 6, 7]])
    base = np.array(bb(ids))
    np.savez(tmp_path / "s.npz", layers=np.array([7]), vec_l7=np.ones(64, np.float32), scale_l7=np.array([2.0]))
    s = Steering(tmp_path / "s.npz", bb, 0.5)
    assert np.array_equal(np.array(bb(ids)), base)
    s.on = True
    assert not np.allclose(np.array(bb(ids)), base)
    np.testing.assert_allclose(np.array(bb.layers[7](mx.zeros((1, 3, 64)))), 1.0, atol=1e-5)
