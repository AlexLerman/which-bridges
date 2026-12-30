"""LoCoMo (Maharana et al., 2024): ten long two-person conversations in one pool, measured in evidence turns.

A passage is one dated session, its events cut as everywhere else. `pools locomo` also writes event_turns.json: per
event [conversation, [turns it holds]]. The measures count a question's evidence turns, in units: our events, or the RAG
baseline's two-sentence chunks. A second table scores the same rankings as published systems do, which search one
conversation at a time. LoCoMo is CC BY-NC 4.0: its file is downloaded, and none of its text is in this repository.

  locomo-rag   the baseline's ranking of the pooled turns' chunks (GPU)
  locomo       the table and its paired intervals, from finished loops or from saved measures
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .dates import resolve, session_date
from .measures import arm_view, cut_budget, read_loop
from .pool import Pool
from .text import normalize_words, stamp, time_left

URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json"
)
SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
TYPES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}  # 5, adversarial, has no evidence
KS = (5, 10, 16)
BUDGET = 600
TURN_K, SESSION_K, UNIT_K = (5, 10, 25, 50), (2, 5, 10), (10, 20)  # the published protocols


# --- the benchmark file -----------------------------------------------------------------------------------------------


def find_file(directory: Path | None, out: Path) -> Path:
    """locomo10.json: from `directory` when it is there, else downloaded (a pinned revision) to `out`."""
    if directory is not None and (Path(directory) / "locomo10.json").is_file():
        return Path(directory) / "locomo10.json"
    f = Path(out) / "locomo10.json"
    if not f.is_file():
        import urllib.request

        data = urllib.request.urlopen(URL, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit(f"{URL}: not the file the paper used")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return f


def session_numbers(conv: dict) -> list[int]:
    return sorted(int(m.group(1)) for k in conv if (m := re.fullmatch(r"session_(\d+)", k)) and conv[k])


def turn_text(turn: dict, said_on=None) -> str:
    """ "Name: what was said [shares a photo's caption]"; said_on: with its relative dates resolved."""
    text = turn["text"] if said_on is None else resolve(turn["text"], said_on)
    return f"{turn['speaker']}: {text}" + (f" [shares {turn['blip_caption']}]" if turn.get("blip_caption") else "")


def session_text(conv: dict, n: int) -> tuple[str, list[tuple[int, int, str]]]:
    """(a session as a passage: a header with both speakers and the date, then a line a turn; each turn's (start, end,
    id))."""
    text = f"Conversation between {conv['speaker_a']} and {conv['speaker_b']} at {conv[f'session_{n}_date_time']}:\n\n"
    spans = []
    for i, t in enumerate(conv[f"session_{n}"]):
        line = turn_text(t)
        text += "\n" * (i > 0)
        spans.append((len(text), len(text) + len(line), t["dia_id"]))
        text += line
    return text.rstrip(), spans  # as every passage, without outer spaces


def evidence(qa: dict) -> list[str]:
    return re.findall(r"D\d+:\d+", " ".join(qa["evidence"]))


def items(data: list[dict]) -> list[dict]:
    """The 1,536 questions of categories 1-4 with evidence, in data.convert's format; a question's paragraphs are its
    conversation's sessions, so the pool holds every conversation once, each in time order."""
    out = []
    for ci, s in enumerate(data):
        conv = s["conversation"]
        sessions = [(n, conv[f"session_{n}_date_time"], session_text(conv, n)[0]) for n in session_numbers(conv)]
        for qi, qa in enumerate(s["qa"]):
            if qa["category"] in TYPES and qa.get("evidence"):
                held = {int(t[1:].split(":")[0]) for t in evidence(qa)}
                out.append(
                    {
                        "id": f"c{ci}q{qi}",
                        "type": TYPES[qa["category"]],
                        "question": qa["question"],
                        "answer": str(qa.get("answer", "")),
                        "aliases": [],
                        "paragraphs": [(date, text, n in held) for n, date, text in sessions],
                        "raw": qa,
                    }
                )
    return out


# --- gold -------------------------------------------------------------------------------------------------------------


def turns_of(event: str, text: str, spans: list[tuple[int, int, str]]) -> list[str]:
    """The turns an event holds: its text located in its session's, else the turns with half its words."""
    e = event.strip()
    at = text.find(e[:40]) if e else -1
    if at >= 0:
        return [t for a, b, t in spans if a < at + len(e) and b > at]
    w = set(normalize_words(event))
    return [t for a, b, t in spans if w and len(w & set(normalize_words(text[a:b]))) >= 0.5 * len(w)]


def event_turns(
    data: list[dict], number: dict[tuple[str, str], int], pool: Pool, decode
) -> dict[int, tuple[int, list[str]]]:
    """{event: (conversation, turns)} over the whole pool; number = the passages' numbers by (date, text)."""
    runs, out = pool.by_passage(), {}
    for ci, s in enumerate(data):
        conv = s["conversation"]
        for n in session_numbers(conv):
            text, spans = session_text(conv, n)
            for e in runs[number[(conv[f"session_{n}_date_time"], text)]]:
                out[e] = (ci, turns_of(decode(pool.tokens(e)), text, spans))
    return dict(sorted(out.items()))


def gold_row(q: dict, sessions: list[int], runs: dict[int, list[int]], turns: dict[int, tuple[int, list[str]]]) -> dict:
    """chain = the evidence sessions, ev_gold = per session the events holding an evidence turn (None: no event
    does)."""
    want = set(evidence(q["raw"]))
    ev = [[e for e in runs[p] if want & set(turns[e][1])] or None for p in sorted(sessions)]
    return {"chain": sorted(sessions), "ev_gold": ev, "type": q["type"], "turns": sorted(want)}


# --- the RAG baseline -------------------------------------------------------------------------------------------------


def rag_chunks(data: list[dict], n_tokens) -> list:
    """Two-sentence chunks within each session, relative dates resolved; a chunk's labels are its turns' ids."""
    from .rag import sentence_chunks

    parts, conv_of = [], []
    for ci, s in enumerate(data):
        conv = s["conversation"]
        for n in session_numbers(conv):
            said = session_date(conv[f"session_{n}_date_time"])
            parts.append([(turn_text(t, said), t["dia_id"]) for t in conv[f"session_{n}"]])
            conv_of.append(ci)
    return [(conv_of[c.passage], c) for c in sentence_chunks(parts, n_tokens)]


def add_rag_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pool-dir", type=Path, required=True, help="pools/locomo")
    ap.add_argument(
        "--benchmarks", type=Path, help="a folder with locomo10.json (default: the one `pools locomo` downloaded)"
    )
    ap.add_argument("--model", type=Path, required=True, help="Qwen3.5-4B (its tokenizer measures sentences)")
    ap.add_argument("--embedder", type=Path, required=True)
    ap.add_argument("--reranker", type=Path, required=True)
    ap.add_argument("--rerank-top", type=int, default=50)
    ap.add_argument(
        "--keep", type=int, default=200, help="chunks ranked: the reranked ones, then the fused ranking's next"
    )
    ap.add_argument("--max-questions", type=int)
    ap.add_argument(
        "--out", type=Path, required=True, help="{chunks: [conversation, turns, tokens], ranking: {id: chunks}} (.json)"
    )


def main_rag(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from .data import read_rows
    from .embed import Embedder, Reranker
    from .rag import BM25, fuse

    tok = AutoTokenizer.from_pretrained(str(a.model))

    def n_tokens(s):
        return len(tok.encode(s, add_special_tokens=False))

    chunks = rag_chunks(json.loads(find_file(a.benchmarks, a.pool_dir).read_text(encoding="utf-8")), n_tokens)
    texts = [c.text for _, c in chunks]
    stamp(f"{len(chunks)} chunks; embedding them")
    embedder, reranker = Embedder(a.embedder), Reranker(a.reranker)
    bm25, V = BM25(texts), embedder.embed(texts)
    qs, ranking, t0 = read_rows(a.pool_dir / "gold.jsonl")[: a.max_questions], {}, time.perf_counter()
    for n, q in enumerate(qs, 1):
        fused = fuse([bm25.scores(q["question"]), V @ embedder.embed([q["question"]], query=True)[0]])
        order = np.argsort(-fused, kind="stable")[: a.keep]
        head, rest = order[: a.rerank_top], order[a.rerank_top :]
        sc = reranker.scores(q["question"], [texts[i] for i in head])
        ranking[q["id"]] = [int(i) for i in (*head[np.argsort(-sc, kind="stable")], *rest)]
        if n % 50 == 0 or n == len(qs):
            stamp(time_left(n, len(qs), t0))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps({"chunks": [[ci, sorted(set(c.labels)), n_tokens(c.text)] for ci, c in chunks], "ranking": ranking})
    )


# --- measures ---------------------------------------------------------------------------------------------------------


def turn_measures(ranking: list[list[str]], kept: list[list[str]], tokens: int, want: set[str]) -> dict[str, float]:
    """R@k = the share of the evidence turns in the first k units; every@600 = all of them within the budget."""

    def found(units):
        return want & {t for u in units for t in u}

    return {
        **{f"R@{k}": len(found(ranking[:k])) / len(want) for k in KS},
        f"every@{BUDGET}": float(found(kept) == want),
        f"tokens@{BUDGET}": float(tokens),
    }


def own(units, conversation: int) -> list[list[str]]:
    """Each unit's turns; a unit of another conversation holds none (turn ids repeat across conversations)."""
    return [t if ci == conversation else [] for ci, t in units]


def session_of(turn: str) -> int:
    return int(turn[1:].split(":")[0])


def protocol_measures(units: list[tuple[list[str], list[int]]], want: set[str]) -> dict[str, float]:
    """The published protocols, over the units (turns, sessions) of the question's own conversation, in rank order: the
    share of the evidence turns among the first k distinct turns; of its sessions among the first k distinct sessions;
    and of its sessions that the first k units fall in (`all` = every one)."""

    def distinct(xs, k):
        return set(list(dict.fromkeys(xs))[:k])

    ws, turns, sessions = (
        {session_of(t) for t in want},
        [t for u, _ in units for t in u],
        [s for _, ss in units for s in ss],
    )
    m = {f"turns@{k}": len(want & distinct(turns, k)) / len(want) for k in TURN_K}
    m |= {f"sessions@{k}": len(ws & distinct(sessions, k)) / len(ws) for k in SESSION_K}
    for k in UNIT_K:
        got = ws & {s for _, ss in units[:k] for s in ss}
        m |= {f"units@{k}": len(got) / len(ws), f"units_all@{k}": float(got == ws)}
    return m


def passage_sessions(pool: Pool, turns: dict) -> dict[int, int]:
    """Each passage's session, from its events' turns (a header event holds none)."""
    votes: dict[int, Counter] = defaultdict(Counter)
    for e, (_, ts) in turns.items():
        votes[int(pool.passage[e])].update(session_of(t) for t in ts)
    return {p: c.most_common(1)[0][0] for p, c in votes.items() if c}


def loop_measures(
    row: dict, arm: str, gold: dict, pool: Pool, turns: dict, session: dict[int, int]
) -> dict[str, float]:
    ci = int(row["id"][1:].split("q")[0])
    ranking, last, lg = arm_view(row["rounds"], arm)
    kept = cut_budget(last, lg, pool.length, BUDGET)

    def view(events):
        return own([turns[int(e)] for e in events], ci)

    mine = [
        (turns[int(e)][1], [s for s in [session.get(int(pool.passage[e]))] if s is not None])
        for e in ranking
        if turns[int(e)][0] == ci
    ]
    return {
        **turn_measures(view(ranking), view(kept), sum(pool.length(e) for e in kept), set(gold["turns"])),
        **protocol_measures(mine, set(gold["turns"])),
    }


def rag_measures(ranked: list[int], gold: dict, chunks: list) -> dict[str, float]:
    ci, kept, t = int(gold["id"][1:].split("q")[0]), [], 0
    for c in ranked:
        if t >= BUDGET:
            break
        kept.append(c)
        t += chunks[c][2]

    def view(cs):
        return own([chunks[c][:2] for c in cs], ci)

    mine = [(chunks[c][1], sorted({session_of(x) for x in chunks[c][1]})) for c in ranked if chunks[c][0] == ci]
    return {
        **turn_measures(view(ranked), view(kept), t, set(gold["turns"])),
        **protocol_measures(mine, set(gold["turns"])),
    }


NAMES = {
    "rag": "Hybrid RAG + reranker",
    "round0": "BM25 + judge (round 0)",
    "sag2": "Our SAG2 loop",
    "no_embedder": "+ head, no embedder, no fixes",
    "full": "+ head + fixes",
}
PAIRS = (("full", "sag2"), ("no_embedder", "sag2"), ("full", "no_embedder"), ("full", "rag"), ("sag2", "rag"))


def tables(per: dict[str, dict], types: dict[str, str]) -> str:
    """Means, then paired differences with two 95% intervals: questions resampled, and whole conversations (ten of
    them)."""
    cols, out = ("R@5", "R@10", f"every@{BUDGET}", f"tokens@{BUDGET}"), []
    arms = [n for n in NAMES if all(n in m for m in per.values())]
    groups = [(g, [q for q in per if g == "all" or types[q] == g]) for g in ("multi-hop", "all")]
    for g, ids in groups:
        if ids:
            out += [
                f"{g} ({len(ids)} questions), % of evidence turns / of questions",
                "",
                "| system | " + " | ".join(cols) + " |",
                "| --- |" + " --- |" * len(cols),
            ]
            out += [
                f"| {NAMES[n]} | "
                + " | ".join(
                    f"{mean:.0f}" if c.startswith("tokens") else f"{100 * mean:.1f}"
                    for c, mean in ((c, np.mean([per[q][n][c] for q in ids])) for c in cols)
                )
                + " |"
                for n in arms
            ] + [""]
    out += [
        "| questions | difference | measure | mean | 95%, questions | 95%, conversations | conversations up / down |",
        "|" + " --- |" * 7,
    ]
    rng = np.random.default_rng(0)

    def ci(x):
        return "[{:+.1f}, {:+.1f}]".format(*(100 * np.quantile(x, [0.025, 0.975])))

    for g, ids in groups:
        conv = np.array([q[1:].split("q")[0] for q in ids])
        cs = np.unique(conv)
        for a, b in PAIRS:
            if not ids or a not in arms or b not in arms:
                continue
            for k in (f"every@{BUDGET}", "R@5", "R@10"):
                d = np.array([per[q][a][k] - per[q][b][k] for q in ids])
                by_question = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
                s, n = (np.array([f(d[conv == c]) for c in cs]) for f in (np.sum, len))
                ix = rng.integers(0, len(cs), (10000, len(cs)))
                out.append(
                    f"| {g} | {NAMES[a]} - {NAMES[b]} | {k} | {100 * d.mean():+.1f} | {ci(by_question)} | "
                    f"{ci(s[ix].sum(1) / n[ix].sum(1))} | {int((s > 0).sum())} / {int((s < 0).sum())} |"
                )
    return "\n".join(out) + "\n"


def protocol_table(per: dict[str, dict]) -> str:
    cols = [
        k for k in next(iter(per.values()))["sag2"] if k.split("@")[0] in ("turns", "sessions", "units", "units_all")
    ]
    out = [
        f"Published protocols, the question's own conversation only ({len(per)} questions), %",
        "",
        "| system | " + " | ".join(cols) + " |",
        "| --- |" + " --- |" * len(cols),
    ]
    return (
        "\n".join(
            out
            + [
                f"| {text} | "
                + " | ".join(f"{100 * np.mean([m[n][c] for m in per.values()]):.1f}" for c in cols)
                + " |"
                for n, text in NAMES.items()
                if all(n in m for m in per.values())
            ]
        )
        + "\n"
    )


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--saved", type=Path, help="results/recall/locomo.json.gz; or, from finished runs:")
    ap.add_argument("--pool-dir", type=Path, help="pools/locomo")
    for n, text in (
        ("sag2", "our SAG2 loop (its round 0 is a row too)"),
        ("no-embedder", "the head without the embedder"),
        ("full", "the full system"),
        ("rag", "locomo-rag's file"),
    ):
        ap.add_argument(f"--{n}", type=Path, help=text)
    ap.add_argument("--save", type=Path, help="write the per-question measures (.json.gz)")


def main(a: argparse.Namespace) -> None:
    if a.saved:
        d = json.loads(gzip.decompress(a.saved.read_bytes()))
        per = {q: {n: dict(zip(d["measures"], v)) for n, v in m.items()} for q, m in d["questions"].items()}
        print(tables(per, d["types"]), protocol_table(per), sep="\n")
        return
    if not (a.pool_dir and a.sag2):
        raise SystemExit("give --saved, or --pool-dir and --sag2 (and the other runs)")
    from .data import read_rows

    pool = Pool(a.pool_dir / "pool.npz")
    turns = {int(e): t for e, t in json.loads((a.pool_dir / "event_turns.json").read_text()).items()}
    gold = {r["id"]: r for r in read_rows(a.pool_dir / "gold.jsonl")}
    loops = {n: read_loop(f) for n, f in (("sag2", a.sag2), ("no_embedder", a.no_embedder), ("full", a.full)) if f}
    rag = json.loads(a.rag.read_text()) if a.rag else None
    per, session = {}, passage_sessions(pool, turns)
    for q in loops["sag2"]:
        if all(q in rows for rows in loops.values()) and (rag is None or q in rag["ranking"]):
            per[q] = {n: loop_measures(rows[q], "J2", gold[q], pool, turns, session) for n, rows in loops.items()}
            per[q]["round0"] = loop_measures(loops["sag2"][q], "E0", gold[q], pool, turns, session)
            if rag:
                per[q]["rag"] = rag_measures(rag["ranking"][q], gold[q], rag["chunks"])
    if not per:
        raise SystemExit("no question in every run")
    types = {q: gold[q]["type"] for q in per}
    print(tables(per, types), protocol_table(per), sep="\n")
    if a.save:
        names = list(per[next(iter(per))]["sag2"])
        d = {
            "note": "LoCoMo, evidence turns",
            "measures": names,
            "types": types,
            "questions": {q: {n: [round(m[k], 6) for k in names] for n, m in v.items()} for q, v in per.items()},
        }
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_bytes(gzip.compress(json.dumps(d, separators=(",", ":")).encode(), mtime=0))
