"""The judged retrieval loop: SAG2's (arXiv 2610.22588) with words as bridges, and the head in place of its expansion.

  round 0  the top 100 events of BM25 (or of BM25 + embedder), judged;
  rounds 1 and 2  the 10 best events not yet used as seeds open their words; the round's new events (100, then 20) are
           either SAG2's expansion (the 20 most activated words' events, interleaved) or the head's top-scored
           candidates (every unjudged event any eligible word reaches); the judge reads them with the last pool's best
           30.

`run` writes one row per question to OUT/loop.jsonl (measures.py describes it) and resumes from it.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .data import file_id, read_rows, resume_rows
from .features import FEATURES, LAYOUTS, TextFeatures, candidate_features, shuffled_place
from .head import BridgeHead, FusionHead, head_pick, load_head
from .pool import Pool
from .text import stamp, time_left
from .words import (
    HUB,
    BM25Words,
    HybridWords,
    WordIndex,
    activate,
    expand,
    question_bm25,
    question_units,
    seed_units,
    take_top,
)


@dataclass(frozen=True)
class LoopConfig:
    K: int = 10  # seeds a round
    L: int = 20  # activated words a round (SAG2's expansion)
    N: tuple[int, ...] = (100, 20)  # new events, rounds 1 and 2
    keep: int = 30  # the last pool's best events judged again with the new ones
    k1: float = 1.2
    b: float = 0.75
    live: bool = False  # fix 1, live units: only words that still reach an unjudged event
    seed_nb: int = 0  # fix 2, seed neighbours: each seed's n neighbouring events add their words
    dedup: bool = False  # the duplicate rule: a word that reaches the same unjudged events as a better one is skipped


def run_question(
    q: dict,
    judge,
    pool: Pool,
    words: WordIndex,
    cfg: LoopConfig,
    head: BridgeHead | FusionHead | None = None,
    text: TextFeatures | None = None,
    layout: str = "corpus",
    candidates: dict | None = None,
    place: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    """The rounds of one question: q = {id, read (round 0's events), words (its words in the pool, in order), q_vec}.
    judge(events in corpus order) -> logits. candidates: filled with each round's candidates, features and labels
    (needs q["ev_gold"]; the loop itself never reads gold). place: the events' positions in a shuffled pool."""
    secs = {"judge": 0.0, "expand": 0.0}

    def judged_round(events: list[int], **more) -> dict:
        t = time.perf_counter()
        lg = np.asarray(judge(events), np.float64)
        secs["judge"] += time.perf_counter() - t
        return {"pool": events, "logits": lg.tolist(), "seeds": [], "new": [], "activated": [], **more}

    rounds = [judged_round(sorted(int(e) for e in q["read"]))]
    judged, used = set(rounds[0]["pool"]), set()
    q_words = {int(w) for w in q["words"]}
    q_units = question_units(words, q_words)
    qb = question_bm25(q_units, pool, cfg.k1, cfg.b)
    layout = head.layout if head is not None else layout
    for r, N in enumerate(cfg.N, 1):
        last = rounds[-1]
        logit = dict(zip(last["pool"], last["logits"]))
        order = sorted(last["pool"], key=lambda e: (-logit[e], e))
        seeds = [e for e in order if e not in used][: cfg.K]
        if not seeds:
            break
        used |= set(seeds)
        t = time.perf_counter()
        units, seed_of, excluded = seed_units(pool, words, seeds, q_words, cfg.seed_nb)
        act = activate(seeds, logit, seed_of, units, excluded, q_units, judged if cfg.live else None)
        top = take_top(act, units, cfg.L, judged, cfg.dedup)
        if head is not None or candidates is not None:
            every = take_top(act, units, None, judged, cfg.dedup)
            evs, F = candidate_features(
                units, every, seeds, logit, order, seed_of, q_units, judged, pool, cfg.k1, cfg.b, layout, place
            )
            if text is not None:
                text.fill(F, evs, seeds, q.get("q_vec"), q["words"])
        if head is not None:
            new = head_pick(evs, head.score(q["id"], F), N)
        else:
            new = expand(top, units, qb, judged, pool, N, cfg.k1, cfg.b)
        if candidates is not None:
            still = [h for h, g in enumerate(q["ev_gold"]) if g and not any(int(e) in judged for e in g)]
            hop = {int(e): h for h in still for e in q["ev_gold"][h]}
            candidates.update(
                {
                    f"r{r}_ev": evs,
                    f"r{r}_X": F,
                    f"r{r}_new": np.array(new, np.int64),
                    f"r{r}_hop": np.array([hop.get(int(e), -1) for e in evs], np.int64),
                    f"r{r}_open": np.array(still, np.int64),
                    f"r{r}_seeds": np.array(seeds, np.int64),
                }
            )
        secs["expand"] += time.perf_counter() - t
        if not new:
            break
        judged |= set(new)
        rounds.append(
            judged_round(
                sorted(set(order[: cfg.keep]) | set(new)),
                seeds=seeds,
                new=new,
                activated=[[float(units[c].idf), float(a), len(units[c].events)] for c, a in top],
            )
        )
    return rounds, secs


def in_order_of(place: np.ndarray, judge):
    """The judge reading its events in a shuffled pool's order; the logits come back in the order asked."""

    def judge_shuffled(events: list[int]) -> np.ndarray:
        o = np.argsort(place[np.asarray(events, np.int64)], kind="stable")
        out = np.empty(len(events))
        out[o] = judge([events[i] for i in o])
        return out

    return judge_shuffled


# --- questions --------------------------------------------------------------------------------------------------------


def check_hop_mix(full: list[dict], sel: list[dict], any_mix: bool = False) -> None:
    """The gold files are sorted by hop count, so the first 300 MuSiQue questions are all two-hop. A subset of 50 or
    more must keep the full set's mix (2 points a hop count)."""
    if len(sel) == len(full) or len(sel) < 50:
        return
    fc, sc = Counter(len(q["chain"]) for q in full), Counter(len(q["chain"]) for q in sel)
    n, N = len(sel), len(full)
    bad = [h for h in fc if abs(sc[h] - fc[h] * n / N) > max(1.0, 0.02 * n)]
    mix = ", ".join(f"{h}-hop {sc[h]} (full-set share {fc[h] * n / N:.1f})" for h in sorted(fc))
    if bad and not any_mix:
        raise SystemExit(
            f"hop mix of the {n} questions differs from the full {N}'s ({mix}); use --only-ids with a "
            "proportional list (MuSiQue: data/musique_weighted300_ids.json), or --any-hop-mix on purpose"
        )


def select_questions(rows: list[dict], only_ids: Path | None, max_questions: int | None, any_mix: bool) -> list[dict]:
    sel = rows
    if only_ids:
        ids = json.loads(Path(only_ids).read_text())
        want = set(ids["loop"] if isinstance(ids, dict) else ids)
        sel = [q for q in rows if q["id"] in want]
        if len(sel) != len(want):
            raise SystemExit(f"{only_ids}: {len(want) - len(sel)} ids are not among the questions")
    sel = sel[: max_questions or None]
    check_hop_mix(rows, sel, any_mix)
    return sel


# --- run --------------------------------------------------------------------------------------------------------------


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pool", type=Path, required=True, help="pools/SET/pool.npz (or pool_passages.npz)")
    ap.add_argument("--questions", type=Path, required=True, help="pools/SET/gold.jsonl (or gold_passages.jsonl)")
    ap.add_argument("--model", type=Path, required=True, help="Qwen3.5-4B, MLX 4-bit")
    ap.add_argument("--judge", type=Path, help="the judge adapter, decision.safetensors")
    ap.add_argument(
        "--judge-from",
        type=Path,
        help="no model: take the judge's logits from a finished loop.jsonl (a check "
        "of the loop on the CPU; stops at an event that loop never judged)",
    )
    ap.add_argument(
        "--hosted-judge",
        metavar="MODEL",
        help="a paid decision model instead of the adapter: d1.3-ultra (key in "
        "LIQUID_API_KEY) or a Gemini Decision 2 id (GEMINI_API_KEY); sends the questions and passages to that company",
    )
    ap.add_argument("--max-usd", type=float, help="stop a hosted judge before it could spend more than this")
    ap.add_argument("--out", type=Path, required=True, help="the loop.jsonl to write (or resume)")
    ap.add_argument(
        "--head",
        help="heads/X.npz, or an untrained rank fusion: fusion:4, fusion:6, fusion:words, "
        "fusion:no_embedder; without it, SAG2's expansion",
    )
    ap.add_argument("--embedder", type=Path, help="Qwen3-Embedding-0.6B (the head's embedder features, hybrid round 0)")
    ap.add_argument("--embeddings", type=Path, help="the pool's event-embedding cache (made on first use)")
    ap.add_argument("--round0", choices=("bm25", "hybrid"), default="bm25")
    ap.add_argument("--round0-top", type=int, default=100)
    ap.add_argument("--live-units", action="store_true", help="fix 1")
    ap.add_argument("--seed-neighbors", type=int, default=0, help="fix 2 (the paper: 1)")
    ap.add_argument("--dedup", action="store_true", help="the duplicate rule (every head run, and the fixes)")
    ap.add_argument("--dump-candidates", type=Path, help="save every round's candidates and features (to fit a head)")
    ap.add_argument(
        "--position",
        choices=LAYOUTS,
        default="passage",
        help="the dump's position features (a head brings its own; `fit` can switch a dump to either)",
    )
    ap.add_argument(
        "--shuffle-passages",
        type=int,
        metavar="SEED",
        help="put the pool's passages, kept whole, in a random "
        "order: the judge reads its events, and a corpus-order head measures distances, in that order",
    )
    ap.add_argument("--only-ids", type=Path)
    ap.add_argument("--max-questions", type=int)
    ap.add_argument("--any-hop-mix", action="store_true")
    ap.add_argument("--chunk", type=int, default=16, help="events the judge scores per batch (memory only)")
    ap.add_argument("--cache-gb", type=float, default=2.0, help="MLX's cache of freed buffers")


def replay_judge(path: Path):
    """judge_for(q) from a finished loop: the logits it saved, round by round."""
    rows = {r["id"]: r["rounds"] for r in read_rows(path)}

    def judge_for(q):
        rounds, k = rows[q["id"]], iter(range(99))

        def judge(events):
            i = next(k)
            saved = dict(zip(rounds[i]["pool"], rounds[i]["logits"])) if i < len(rounds) else {}
            missing = [e for e in events if e not in saved]
            if missing:
                raise SystemExit(
                    f"{q['id']} round {i}: {len(missing)} of {len(events)} events were not judged in {path}"
                )
            return [saved[e] for e in events]

        return judge

    return judge_for


def run_settings(a: argparse.Namespace, cfg: LoopConfig) -> dict:
    """What decides a run's results; files count by their content, not their path."""
    judge = a.hosted_judge or (f"replay {file_id(a.judge_from)}" if a.judge_from else file_id(a.judge))
    head = a.head if a.head is None or a.head.startswith("fusion:") else file_id(a.head)
    return {
        "pool": file_id(a.pool),
        "model": a.model.name,
        "judge": judge,
        "head": head,
        "round0": a.round0,
        "round0_top": a.round0_top,
        "shuffle_passages": a.shuffle_passages,
        **asdict(cfg),
        "dump_position": a.position if a.dump_candidates else None,
    }


def main(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    if sum(map(bool, (a.judge, a.judge_from, a.hosted_judge))) != 1:
        raise SystemExit(
            "give one of --judge (the adapter), --hosted-judge (a paid model) and --judge-from (a finished loop)"
        )
    head = load_head(a.head) if a.head else None
    if head is not None and not a.dedup:
        raise SystemExit("--head: every head and fusion of the paper ran with the duplicate rule; add --dedup")
    if a.shuffle_passages is not None and a.dump_candidates:
        raise SystemExit("--dump-candidates keeps the file order (`fit --position passage` gives the order-free head)")
    cfg = LoopConfig(live=a.live_units, seed_nb=a.seed_neighbors, dedup=a.dedup)
    pool = Pool(a.pool)
    place = shuffled_place(pool.passage, a.shuffle_passages) if a.shuffle_passages is not None else None
    tok = AutoTokenizer.from_pretrained(str(a.model))
    words = WordIndex(pool, lambda t: tok.decode([t]), HUB)
    ranker = BM25Words(words, pool)
    dense = a.round0 == "hybrid" or a.dump_candidates is not None or (head is not None and head.dense)
    text = None
    if dense or (head is not None and head.phrases):
        embedder = None
        if dense:
            if not (a.embedder and a.embeddings):
                raise SystemExit("this run reads embeddings: give --embedder and --embeddings")
            from .embed import Embedder

            embedder = Embedder(a.embedder)
        text = TextFeatures(pool, words, a.embeddings, tok.decode, embedder, dense=dense)
    if a.round0 == "hybrid":
        ranker = HybridWords(ranker, text.V, text.question)
    every = read_rows(a.questions)
    if len(every) and "val" in every[0] and not a.only_ids:
        raise SystemExit(
            "the training questions: give --only-ids data/musique_train_ids.json (the 145 the judge was not trained on)"
        )
    qs = select_questions(every, a.only_ids, a.max_questions, a.any_hop_mix)
    done = {r["id"] for r in resume_rows(a.out, run_settings(a, cfg))}
    todo = [q for q in qs if q["id"] not in done]
    if a.dump_candidates:
        a.dump_candidates.mkdir(parents=True, exist_ok=True)
        (a.dump_candidates / "features.json").write_text(json.dumps(FEATURES))
        lost = [q for q in done if not (a.dump_candidates / f"{q}.npz").exists()]
        if lost:
            raise SystemExit(
                f"{a.dump_candidates} lacks {len(lost)} questions done in {a.out}: remove {a.out} to restart"
            )
    stamp(
        f"{len(qs)} questions ({len(done)} done); {pool.E} events, {len(words.vocab)} words; "
        f"round 0 {ranker.name} top {a.round0_top}; "
        f"{json.dumps(asdict(cfg))}; head {head.path + ' (' + head.layout + ')' if head else None}; "
        f"passages in {'file order' if place is None else 'a random order'}"
    )
    if not todo:
        return
    if a.judge_from:
        judge_for = replay_judge(a.judge_from)
    elif a.hosted_judge:
        from .hosted import HostedJudge

        judge_for = HostedJudge(a.hosted_judge, pool, tok.decode, a.out, max_usd=a.max_usd).for_question
    else:
        from .judge import Judge

        judge_for = Judge(a.model, a.judge, pool, chunk=a.chunk, cache_gb=a.cache_gb).for_question
    t0 = time.perf_counter()
    with open(a.out, "a") as f:
        for n, q in enumerate(todo, 1):
            t = time.perf_counter()
            ranked = ranker.top(q["question"], a.round0_top)
            q = {
                **q,
                "read": [e for e, _ in ranked],
                "words": words.word_seq(tok.encode("\nQuestion: " + q["question"], add_special_tokens=False)),
                "q_vec": text.question(q["question"]) if text is not None else None,
            }
            cands = {} if a.dump_candidates else None
            judge = judge_for(q) if place is None else in_order_of(place, judge_for(q))
            rounds, secs = run_question(q, judge, pool, words, cfg, head, text, a.position, cands, place)
            secs["total"] = time.perf_counter() - t
            if cands is not None:
                np.savez_compressed(a.dump_candidates / f"{q['id']}.npz", **cands)
            order = {} if place is None else {"shuffle_passages": a.shuffle_passages}
            f.write(
                json.dumps(
                    {
                        **{k: q[k] for k in ("id", "hops", "chain", "ev_gold")},
                        **order,
                        "rounds": rounds,
                        "secs": {k: round(v, 3) for k, v in secs.items()},
                        ranker.name: [[e, round(s, 6)] for e, s in ranked],
                    }
                )
                + "\n"
            )
            f.flush()
            if n <= 3 or n % 10 == 0 or n == len(todo):
                stamp(
                    f"{time_left(n, len(todo), t0)} | last {secs['total']:.1f} s "
                    f"(judge {secs['judge']:.1f}, expansion {secs['expand']:.1f})"
                )
    stamp(f"wrote {a.out}")
