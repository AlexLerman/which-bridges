"""Pools and gold from the public files: HippoRAG 2's 1,000-question subsets (MuSiQue, 2WikiMultiHopQA, HotpotQA; test
only), LoCoMo (test only; locomo.py) and 1,000 questions of MuSiQue's training split (the head's fit).

Layout under a data folder D (default: pools/):
  D/<set>/pool.npz            events, D/<set>/pool_passages.npz whole passages
  D/<set>/passages.json       [title, text] of every passage
  D/<set>/gold.jsonl          {id, question, answer, aliases, hops, chain, ev_gold}; gold_passages.jsonl in passage
                              units
chain = the supporting passages, one per hop; ev_gold = per hop, the events that hold its answer (None: none located).
The gold labels use text rules (below); the loop never reads them.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

from . import locomo
from .pool import Pool, map_gold, passage_pool, save_pool
from .text import cut_events, normalize_words, sentence_ends, stamp

REPO = "osunlp/HippoRAG_2"
REVISION = "5ec05b38deecc3318bb432c69865959c56058990"
FILES = {"musique": "musique.json", "2wiki": "2wikimultihopqa.json", "hotpotqa": "hotpotqa.json"}
SETS = (*FILES, "locomo", "musique_train")


def find_file(name: str, directory: Path | None) -> Path:
    """The benchmark file: from `directory` when given, else downloaded from Hugging Face at a pinned revision."""
    if directory is not None:
        for f in (Path(directory) / FILES[name], Path(directory) / f"hipporag2_{FILES[name]}"):
            if f.is_file():
                return f
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, FILES[name], repo_type="dataset", revision=REVISION))


# --- questions --------------------------------------------------------------------------------------------------------


def convert(name: str, x: dict) -> dict:
    """{id, type, question, answer, aliases, paragraphs: [(title, text, supporting)]}."""
    if name.startswith("musique"):
        ps = [(p["title"], p["paragraph_text"].strip(), bool(p["is_supporting"])) for p in x["paragraphs"]]
        return {
            "id": x["id"],
            "type": x["id"][:4],
            "question": x["question"],
            "answer": str(x["answer"]),
            "aliases": [str(a) for a in x.get("answer_aliases") or []],
            "paragraphs": ps,
            "raw": x,
        }
    gold = {t for t, _ in x["supporting_facts"]}
    ps = [(t, "".join(ss).strip(), t in gold) for t, ss in x["context"]]
    return {
        "id": x["_id"],
        "type": x["type"],
        "question": x["question"],
        "answer": str(x["answer"]),
        "aliases": [],
        "paragraphs": ps,
        "raw": x,
    }


def ordered(items: list[dict], per_type: int = 1000) -> list[dict]:
    """The questions in the pools' order: by type, each type's shuffled with one seeded generator."""
    rng, by = random.Random(0), {}
    for q in items:
        by.setdefault(q["type"], []).append(q)
    return [q for t in sorted(by) for q in rng.sample(by[t], min(per_type, len(by[t])))]


def passages_of(items: list[dict]) -> dict[tuple[str, str], int]:
    """Every distinct (title, text) of the questions' paragraphs, numbered in question order. NOTE: a question's
    paragraphs, gold and distractors, therefore sit side by side in the pool (see the README, "The order of the
    corpus")."""
    seen: dict[tuple[str, str], int] = {}
    for q in items:
        for t, x, _ in q["paragraphs"]:
            seen.setdefault((t, x), len(seen))
    return seen


# --- MuSiQue train ----------------------------------------------------------------------------------------------------


def norm_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def without_test_passages(x: dict, test_paragraphs: set[str]) -> dict:
    """A training question without the distractors that are test passages (supporting paragraphs never are, for the
    listed ids); question_decomposition's indices follow."""
    keep, remap = [], {}
    for i, p in enumerate(x["paragraphs"]):
        if norm_text(p["paragraph_text"]) in test_paragraphs:
            if p.get("is_supporting"):
                raise ValueError(f"{x['id']}: a supporting paragraph is a test passage")
            continue
        remap[i] = len(keep)
        keep.append(p)
    dec = [{**d, "paragraph_support_idx": remap[d["paragraph_support_idx"]]} for d in x["question_decomposition"]]
    return {**x, "paragraphs": keep, "question_decomposition": dec}


# --- gold -------------------------------------------------------------------------------------------------------------


def musique_hops(x: dict, gold: list[int], runs: dict[int, list[int]], text: dict[int, str]) -> tuple[list[int], list]:
    """(chain, ev_gold): each decomposition step's supporting paragraph matched to a pool passage by word overlap, and
    that passage's events that hold the hop's answer (the last hop: the final answer or an alias too)."""

    def nw(t):
        return " ".join(normalize_words(t))

    joined = {e: f" {nw(text[e])} " for p in gold for e in runs[p]}
    words = {p: set(" ".join(joined[e] for e in runs[p]).split()) for p in gold}
    chain, ev_gold, last = [], [], len(x["question_decomposition"]) - 1
    for k, dec in enumerate(x["question_decomposition"]):
        par = x["paragraphs"][dec["paragraph_support_idx"]]
        w = set(nw(par["title"] + " " + par["paragraph_text"]).split())
        p = max(gold, key=lambda g: len(w & words[g]) / max(1, len(w | words[g])))
        ans = [str(dec["answer"])] + (
            [str(x["answer"])] + [str(v) for v in x.get("answer_aliases") or []] if k == last else []
        )
        ans = [f" {nw(v)} " for v in ans if nw(v)]
        chain.append(int(p))
        ev_gold.append(sorted(e for e in runs[p] if any(a in joined[e] for a in ans)) or None)
    return chain, ev_gold


def sentence_events(
    sentences: list[str], events: list[int], text: dict[int, str], min_share: float = 0.6
) -> list[int] | None:
    """The events holding a supporting sentence (at least min_share of its words), else the best-overlapping one."""
    best, got = (0.0, None), set()
    ev_words = {e: set(normalize_words(text[e])) for e in events}
    for s in sentences:
        w = set(normalize_words(s))
        if not w:
            continue
        for e in events:
            share = len(w & ev_words[e]) / len(w)
            if share >= min_share:
                got.add(e)
            if share > best[0]:
                best = (share, e)
    return sorted(got) if got else [best[1]] if best[1] is not None else None


def fact_hops(q: dict, own: dict[str, int], runs: dict[int, list[int]], text: dict[int, str]) -> tuple[list[int], list]:
    """(chain, ev_gold) from 2WikiMultiHopQA's / HotpotQA's supporting_facts (title, sentence number)."""
    sents: dict[str, list[str]] = {}
    for t, ss in q["raw"]["context"]:
        sents.setdefault(t, ss)
    facts = q["raw"]["supporting_facts"]
    titles = list(dict.fromkeys(t for t, _ in facts))
    ev = [
        sentence_events([sents[t][i] for tt, i in facts if tt == t and 0 <= i < len(sents[t])], runs[own[t]], text)
        for t in titles
    ]
    return [own[t] for t in titles], ev


# --- build ------------------------------------------------------------------------------------------------------------


def build(
    name: str,
    tokenizer,
    out: Path,
    benchmarks: Path | None = None,
    musique_train: Path | None = None,
    train_ids: Path | None = None,
) -> tuple[Pool, list[dict]]:
    """Writes D/<name>/ (see the module's docstring) and returns the event pool and its gold rows."""
    test_name = "musique" if name == "musique_train" else name
    d = Path(out) / name
    raw = json.loads(
        (locomo.find_file(benchmarks, d) if name == "locomo" else find_file(test_name, benchmarks)).read_text(
            encoding="utf-8"
        )
    )
    val: dict[str, bool] = {}
    if name == "musique_train":
        if musique_train is None or train_ids is None:
            raise SystemExit("musique_train needs --musique-train musique_ans_v1.0_train.jsonl and --train-ids")
        test_paragraphs = {norm_text(p["paragraph_text"]) for x in raw for p in x["paragraphs"]}
        listed = json.loads(Path(train_ids).read_text())
        val = {i: i in set(listed["val"]) for i in listed["ids"]}
        found = {}
        with open(musique_train, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if x["id"] in val:
                    found[x["id"]] = x
        missing = [i for i in val if i not in found]
        if missing:
            raise SystemExit(f"{len(missing)} listed ids are not in {musique_train}, e.g. {missing[:2]}")
        raw = [without_test_passages(found[i], test_paragraphs) for i in listed["ids"]]
        items = [convert(name, x) for x in raw]  # the listed order is the pool's
    else:
        items = ordered(locomo.items(raw) if name == "locomo" else [convert(name, x) for x in raw])
    number = passages_of(items)
    ends = sentence_ends(tokenizer)
    ids, off, passage = [], [0], []
    for (title, text), p in number.items():
        for ev in cut_events(tokenizer.encode(f"Document: {title}\n\n{text}", add_special_tokens=False), ends):
            ids += ev
            off.append(len(ids))
            passage.append(p)
    save_pool(d / "pool.npz", ids, off, passage)
    pool = Pool(d / "pool.npz")
    runs, text = pool.by_passage(), {}
    rows = []
    if name == "locomo":
        turns = locomo.event_turns(raw, number, pool, tokenizer.decode)
        (d / "event_turns.json").write_text(json.dumps(turns))
    for q in items:
        own = {t: number[(t, x)] for t, x, s in q["paragraphs"] if s}
        gold = list(dict.fromkeys(number[(t, x)] for t, x, s in q["paragraphs"] if s))
        if name == "locomo":
            row = locomo.gold_row(q, gold, runs, turns)
            rows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "answer": q["answer"],
                    "aliases": [],
                    "hops": len(row["chain"]),
                    **row,
                }
            )
            continue
        for p in gold:
            for e in runs[p]:
                if e not in text:
                    text[e] = tokenizer.decode(pool.tokens(e)).strip()
        if name.startswith("musique"):
            chain, ev = musique_hops(q["raw"], gold, runs, text)
        else:
            chain, ev = fact_hops(q, own, runs, text)
        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "answer": q["answer"],
                "aliases": q["aliases"],
                "hops": len(chain),
                "chain": chain,
                "ev_gold": ev,
                **({"val": val[q["id"]]} if val else {}),
            }
        )
    write_rows(d / "gold.jsonl", rows)
    (d / "passages.json").write_text(json.dumps(list(number), ensure_ascii=False), encoding="utf-8")
    z, unit = passage_pool(pool)
    save_pool(d / "pool_passages.npz", z["ids"], z["off"], z["passage"])
    write_rows(d / "gold_passages.jsonl", [map_gold(r, unit, lambda c: c) for r in rows])  # a unit is its passage
    stamp(f"{name}: {len(number)} passages, {pool.E} events, {len(rows)} questions -> {d}")
    return pool, rows


def write_rows(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    """The rows of a .jsonl or .jsonl.gz."""
    raw = Path(path).read_bytes()
    text = (gzip.decompress(raw) if str(path).endswith(".gz") else raw).decode("utf-8")
    return [json.loads(x) for x in text.split("\n") if x.strip()]


def drop_partial_line(path: Path) -> None:
    """Cuts off a last line without its newline: what a run stopped in the middle of a write leaves behind."""
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])


def resume_rows(path: Path, settings: dict) -> list[dict]:
    """The rows an earlier run left in `path`, to resume from. The run's settings are kept beside it
    (<path>.settings.json): a file made with other settings stops here, so one file never mixes two systems."""
    path, kept = Path(path), Path(f"{path}.settings.json")
    settings = json.loads(json.dumps(settings))  # as they come back from the file
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        drop_partial_line(path)
    rows = read_rows(path) if path.exists() else []
    if rows:
        before = json.loads(kept.read_text()) if kept.exists() else {}
        changed = sorted(k for k in {*before, *settings} if before.get(k) != settings.get(k))
        if changed:
            raise SystemExit(
                f"{path} was made with other settings ({', '.join(changed)}): give another --out, or remove it"
            )
    kept.write_text(json.dumps(settings, indent=1) + "\n")
    return rows


def file_id(path: Path | str) -> str:
    """A short checksum of a file's content."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def fingerprint(pool: Pool, rows: list[dict]) -> dict:
    """What data/pools.json records for a pool, so a rebuilt one can be compared with the paper's."""

    def h(b):
        return hashlib.sha256(b).hexdigest()

    gold = json.dumps([[r["id"], r["chain"], r["ev_gold"]] for r in rows], separators=(",", ":")).encode()
    return {
        "passages": int(pool.passage.max()) + 1,
        "events": pool.E,
        "questions": len(rows),
        "ids_sha256": h(np.asarray(pool.ids, np.int32).tobytes()),
        "off_sha256": h(pool.off.astype(np.int64).tobytes()),
        "passage_sha256": h(pool.passage.astype(np.int64).tobytes()),
        "gold_sha256": h(gold),
    }


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("sets", nargs="+", choices=SETS)
    ap.add_argument("--model", type=Path, required=True, help="the Qwen3.5-4B folder (its tokenizer only)")
    ap.add_argument("--out", type=Path, default=Path("pools"))
    ap.add_argument(
        "--benchmarks", type=Path, help="a folder with HippoRAG 2's files and locomo10.json (default: download them)"
    )
    ap.add_argument("--musique-train", type=Path, help="MuSiQue's musique_ans_v1.0_train.jsonl (musique_train)")
    ap.add_argument("--train-ids", type=Path, default=Path("data/musique_train_ids.json"))
    ap.add_argument(
        "--expect", type=Path, default=Path("data/pools.json"), help="the paper's pools; a difference stops"
    )


def main(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(a.model))
    want = json.loads(a.expect.read_text()) if a.expect and a.expect.is_file() else {}
    for name in a.sets:
        got = fingerprint(*build(name, tok, a.out, a.benchmarks, a.musique_train, a.train_ids))
        if name in want:
            bad = [k for k in got if got[k] != want[name][k]]
            if bad:
                raise SystemExit(f"{name}: not the paper's pool ({', '.join(bad)} differ)")
            stamp(f"{name}: identical to the paper's pool and gold")
