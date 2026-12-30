"""The answer baseline, hybrid RAG + reranker: BM25 and Qwen3-Embedding-0.6B over two-sentence chunks of the same passages,
fused by reciprocal rank; Qwen3-Reranker-0.6B reorders the fused top 50; the reader gets the top 16 chunks, each with its
neighbour on either side, in corpus order. `rag` writes {question id: excerpts}, which `read --excerpts` answers from;
--out-short writes the best four chunks alone too (about as long as five events), from the same retrieval."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from .data import read_rows
from .text import normalize_words, stamp


@dataclass
class Chunk:
    text: str
    passage: int
    labels: list = field(default_factory=list)  # of the parts it was cut from


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]


def sentence_chunks(passages: list, n_tokens, sentences: int = 2, min_tokens: int = 8) -> list[Chunk]:
    """Chunks of `sentences` sentences within each passage; a sentence under min_tokens tokens joins the next. A passage is
    its text, or a list of (text, label) parts, whose labels its chunks carry."""
    out = []
    for p, parts in enumerate(passages):
        merged, buf, labels = [], [], []
        for text, label in [(parts, None)] if isinstance(parts, str) else parts:
            for s in split_sentences(text):
                buf.append(s)
                labels.append(label)
                if n_tokens(" ".join(buf)) >= min_tokens:
                    merged.append((" ".join(buf), labels))
                    buf, labels = [], []
        if buf:
            merged.append((" ".join(buf), labels))
        for i in range(0, len(merged), sentences):
            part = merged[i: i + sentences]
            out.append(Chunk(" ".join(t for t, _ in part), p, [x for _, ls in part for x in ls]))
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        tf = [Counter(normalize_words(d)) for d in docs]
        self.n, self.k1, self.b = len(docs), k1, b
        self.lens = np.array([sum(d.values()) for d in tf], dtype=float)
        self.avg = self.lens.mean() if docs else 1.0
        post: dict[str, tuple[list, list]] = {}
        for i, d in enumerate(tf):
            for w, c in d.items():
                ix, cs = post.setdefault(w, ([], []))
                ix.append(i)
                cs.append(c)
        self.post = {w: (np.array(i), np.array(c, dtype=float)) for w, (i, c) in post.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        for w in sorted(set(normalize_words(query))):
            if w in self.post:
                i, tf = self.post[w]
                idf = math.log(1 + (self.n - len(i) + 0.5) / (len(i) + 0.5))
                s[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return s


def fuse(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of score arrays (ties: index order)."""
    fused = np.zeros(len(rankings[0]))
    for sc in rankings:
        ranks = np.empty(len(sc))
        ranks[np.argsort(-sc, kind="stable")] = np.arange(len(sc))
        fused += 1.0 / (k + 1 + ranks)
    return fused


def pick(chunks: list[Chunk], ranked: list[int], top: int = 16, neighbours: int = 1) -> list[int]:
    """The top chunks and their neighbours in the same passage, in corpus order."""
    out = set()
    for i in ranked[:top]:
        out |= {j for j in range(i - neighbours, i + neighbours + 1) if 0 <= j < len(chunks) and chunks[j].passage == chunks[i].passage}
    return sorted(out)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pool-dir", type=Path, required=True, help="pools/SET (passages.json, gold.jsonl)")
    ap.add_argument("--model", type=Path, required=True, help="Qwen3.5-4B (its tokenizer measures sentences)")
    ap.add_argument("--embedder", type=Path, required=True)
    ap.add_argument("--reranker", type=Path, required=True)
    ap.add_argument("--rerank-top", type=int, default=50)
    ap.add_argument("--only-ids", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="{question id: excerpts} (.json)")
    ap.add_argument("--out-short", type=Path, help="the same from the best --short-top chunks, without neighbours")
    ap.add_argument("--short-top", type=int, default=4)


def main(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from .embed import Embedder, Reranker

    passages = json.loads((a.pool_dir / "passages.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(a.model))
    chunks = sentence_chunks([x for _, x in passages], lambda s: len(tok.encode(s, add_special_tokens=False)))
    stamp(f"{len(chunks)} chunks of {len(passages)} passages; embedding them")
    embedder, reranker = Embedder(a.embedder), Reranker(a.reranker)
    bm25, V = BM25([c.text for c in chunks]), embedder.embed([c.text for c in chunks])
    qs = read_rows(a.pool_dir / "gold.jsonl")
    if a.only_ids:
        want = set(json.loads(a.only_ids.read_text()))
        qs = [q for q in qs if q["id"] in want]
    out, short, t0 = {}, {}, time.perf_counter()
    excerpts = lambda kept: "\n".join(f"[{passages[chunks[j].passage][0]}] {chunks[j].text}" for j in kept)  # noqa: E731
    for n, q in enumerate(qs, 1):
        fused = fuse([bm25.scores(q["question"]), V @ embedder.embed([q["question"]], query=True)[0]])
        head = np.argsort(-fused, kind="stable")[: a.rerank_top]
        sc = reranker.scores(q["question"], [chunks[i].text for i in head])
        ranked = [int(i) for i in head[np.argsort(-sc, kind="stable")]]
        out[q["id"]], short[q["id"]] = excerpts(pick(chunks, ranked)), excerpts(pick(chunks, ranked, a.short_top, 0))
        if n % 10 == 0 or n == len(qs):
            el = (time.perf_counter() - t0) / 60
            stamp(f"{n}/{len(qs)} | {el:.1f} min elapsed, ~{el / n * (len(qs) - n):.0f} min left")
    for path, x in ((a.out, out), (a.out_short, short)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
