"""Words as bridges: the pool's word index, BM25 and hybrid round 0, and the units a round's seeds open."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .pool import Pool
from .text import event_words

HUB = 0.01  # a word in more than max(2, HUB x events) events weighs 0


def idf_of(df: int, E: int, hub: float) -> float:
    return 0.0 if df == 0 or df > max(2, hub * E) else math.log((E + 1) / (df + 1))


@dataclass
class Unit:
    """A word: where it occurs among the round's seed words, its events with counts, its idf."""

    members: np.ndarray
    events: np.ndarray  # sorted
    counts: np.ndarray
    idf: float


def count_in(u: Unit, e: int) -> int:
    i = np.searchsorted(u.events, e)
    return int(u.counts[i]) if i < len(u.events) and u.events[i] == e else 0


class WordIndex:
    """The pool's words: every occurrence (its token and word), each word's events with counts, and idf (0 for a hub).
    decode(token id) -> its text."""

    def __init__(self, pool: Pool, decode, hub: float = HUB):
        self.decode, self.vocab = decode, {}
        self.text = {int(t): decode(int(t)) for t in np.unique(pool.ids)}
        occ_tok, occ_word, occ_ev = [], [], []
        for e in range(pool.E):
            a, b = int(pool.off[e]), int(pool.off[e + 1])
            for pos, w in event_words([self.text[int(t)] for t in pool.ids[a:b]]):
                occ_tok.append(a + pos)
                occ_word.append(self.vocab.setdefault(w, len(self.vocab)))
                occ_ev.append(e)
        self.occ_tok = np.asarray(occ_tok, np.int64)  # ascending
        self.occ_word = np.asarray(occ_word, np.int64)
        W, base = len(self.vocab), pool.E + 2
        pairs, self.pc = np.unique(self.occ_word * base + np.asarray(occ_ev, np.int64), return_counts=True)
        self.pw, self.pe = pairs // base, pairs % base
        self.wstart = np.searchsorted(self.pw, np.arange(W + 1))
        self.idf = np.array([idf_of(int(n), pool.E, hub) for n in np.diff(self.wstart)])

    def postings(self, w: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.wstart[w]), int(self.wstart[w + 1])
        return self.pe[a:b].astype(np.int64), self.pc[a:b].astype(np.int64)

    def word_seq(self, token_ids: list[int]) -> np.ndarray:
        """The pool word ids of a token sequence's words, in order (words not in the pool left out)."""
        texts = [self.text.get(int(t)) or self.decode(int(t)) for t in token_ids]
        return np.array([self.vocab[w] for _, w in event_words(texts) if w in self.vocab], np.int64)

    def event_seq(self, pool: Pool, e: int) -> np.ndarray:
        """An event's word ids, in order."""
        lo, hi = np.searchsorted(self.occ_tok, [int(pool.off[e]), int(pool.off[e + 1])])
        return self.occ_word[lo:hi]


# --- round 0 ----------------------------------------------------------------------------------------------------------


class BM25Words:
    """Okapi BM25 over the pool's events: idf = log(1 + (N - df + 0.5) / (df + 0.5)) with no hub cut; the query is the
    question's distinct pool words. Ties go to the earlier event."""

    name = "bm25"

    def __init__(self, words: WordIndex, pool: Pool, k1: float = 1.2, b: float = 0.75):
        self.words, self.k1, self.b, self.E = words, k1, b, pool.E
        df = np.diff(words.wstart).astype(np.float64)
        self.idf = np.log1p((pool.E - df + 0.5) / (df + 0.5))
        self.dl = np.bincount(words.pe, weights=words.pc.astype(np.float64), minlength=pool.E)
        self.avg = float(self.dl.mean()) if pool.E else 1.0

    def scores(self, text: str) -> np.ndarray:
        sc = np.zeros(self.E, np.float64)
        for w in sorted({self.words.vocab[w] for _, w in event_words([text]) if w in self.words.vocab}):
            e, c = self.words.postings(w)
            c = c.astype(np.float64)
            sc[e] += self.idf[w] * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.dl[e] / self.avg))
        return sc

    def top(self, text: str, k: int) -> list[tuple[int, float]]:
        """The k best events (event, score), best first."""
        sc = self.scores(text)
        return [(int(e), float(sc[e])) for e in np.lexsort((np.arange(self.E), -sc))[:k]]


class HybridWords(BM25Words):
    """BM25 and the embedder's cosine, each a full ranking of the events, fused by reciprocal rank: 1 / (rrf + 1 +
    rank)."""

    name = "hybrid"

    def __init__(self, bm25: BM25Words, vectors: np.ndarray, embed_question, rrf: int = 60):
        self.bm25, self.E, self.rrf, self.embed = bm25, bm25.E, int(rrf), embed_question
        self.V = np.asarray(vectors, np.float32)

    def scores(self, text: str) -> np.ndarray:
        fused = np.zeros(self.E, np.float64)
        for sc in (self.bm25.scores(text), self.V @ np.asarray(self.embed(text), np.float32)):
            ranks = np.empty(self.E)
            ranks[np.argsort(-sc, kind="stable")] = np.arange(self.E)
            fused += 1.0 / (self.rrf + 1 + ranks)
        return fused


# --- a round's units --------------------------------------------------------------------------------------------------


def seed_events(pool: Pool, seeds: list[int], n: int) -> tuple[list[int], list[int]]:
    """(the seeds, then their n neighbours a side in their own passages; the seed each event counts for)."""
    evs, owner, seen = list(seeds), list(seeds), set(seeds)
    for d in seeds if n > 0 else ():
        for x in pool.neighbours(d, n):
            if x not in seen:
                seen.add(x)
                evs.append(x)
                owner.append(d)
    return evs, owner


def seed_units(pool: Pool, words: WordIndex, seeds: list[int], q_words: set[int], seed_nb: int = 0):
    """(units, the seed of each word occurrence, the question's own words among them): one unit per word of the seeds
    (and of their neighbours, with seed_nb); a word of the question's is no bridge."""
    evs, owner = seed_events(pool, seeds, seed_nb)
    seqs = [words.event_seq(pool, e) for e in evs]
    W = np.concatenate(seqs) if seqs else np.zeros(0, np.int64)
    seed_of = np.repeat(np.asarray(owner, np.int64), [len(s) for s in seqs])
    units = {}
    for w in np.unique(W).tolist():
        e, c = words.postings(w)
        units[int(w)] = Unit(np.nonzero(W == w)[0], e, c, float(words.idf[w]))
    return units, seed_of, {w for w in units if w in q_words}


def question_units(words: WordIndex, q_words: set[int]) -> dict[int, Unit]:
    out = {}
    for w in sorted(q_words):
        e, c = words.postings(w)
        out[int(w)] = Unit(np.zeros(0, np.int64), e, c, float(words.idf[w]))
    return out


def seed_weights(seeds: list[int], logit: dict[int, float], q_units: dict[int, Unit]) -> tuple[dict, dict]:
    """w(d) = 0.5 + 0.5 p(d) / max p over the seeds; g(d) = the summed idf of the question's words that d holds."""
    p = {d: 1.0 / (1.0 + math.exp(-logit[d])) for d in seeds}
    pmax = max(p.values()) if p else 1.0
    w = {d: 0.5 + 0.5 * p[d] / max(pmax, 1e-9) for d in seeds}
    g = {d: sum(u.idf for u in q_units.values() if u.idf > 0 and count_in(u, d) > 0) for d in seeds}
    return w, g


def term_counts(u: Unit, seed_of: np.ndarray) -> dict[int, int]:
    """The word's occurrences per seed."""
    tf: dict[int, int] = {}
    for m in u.members:
        tf[int(seed_of[m])] = tf.get(int(seed_of[m]), 0) + 1
    return tf


def activate(
    seeds: list[int],
    logit: dict[int, float],
    seed_of: np.ndarray,
    units: dict[int, Unit],
    excluded: set[int],
    q_units: dict[int, Unit],
    judged: set[int] | None = None,
) -> list[tuple[int, float]]:
    """Every eligible word by a(t) = max over seeds d of w(d) (1 + log tf(t, d)) idf(t) (1 + g(d)), best first. judged
    (the live-units fix): words whose events are all judged are left out."""
    w, g = seed_weights(seeds, logit, q_units)
    act = []
    for c, u in units.items():
        if c in excluded or u.idf <= 0 or (judged is not None and all(int(e) in judged for e in u.events)):
            continue
        a = max(w[d] * (1 + math.log(t)) * u.idf * (1 + g[d]) for d, t in term_counts(u, seed_of).items())
        act.append((int(c), float(a)))
    return sorted(act, key=lambda x: (-x[1], x[0]))


def take_top(
    act: list[tuple[int, float]], units: dict[int, Unit], L: int | None, judged: set[int], dedup: bool
) -> list[tuple[int, float]]:
    """The top L of activate()'s ranking; dedup (the duplicate rule): a word whose unjudged events equal an earlier kept
    word's is skipped."""
    if not dedup:
        return act if L is None else act[:L]
    out, seen = [], set()
    for c, a in act:
        key = frozenset(int(e) for e in units[c].events.tolist() if int(e) not in judged)
        if key in seen:
            continue
        seen.add(key)
        out.append((c, a))
        if L is not None and len(out) == L:
            break
    return out


# --- BM25 inside a unit, and SAG2's expansion -------------------------------------------------------------------------


def saturate(c: np.ndarray, length: np.ndarray, avg: float, k1: float, b: float) -> np.ndarray:
    return np.where(c > 0, c * (k1 + 1) / (c + k1 * (1 - b + b * length / avg)), 0.0)


def question_bm25(q_units: dict[int, Unit], pool: Pool, k1: float, b: float) -> dict[int, float]:
    """Each event's BM25 over the question's words (hubs weigh 0)."""
    terms: dict[int, list[float]] = {}
    for u in q_units.values():
        if u.idf <= 0 or not len(u.events):
            continue
        ln = (pool.off[u.events + 1] - pool.off[u.events]).astype(np.float64)
        for e, x in zip(
            u.events.tolist(), (u.idf * saturate(u.counts.astype(np.float64), ln, pool.avglen, k1, b)).tolist()
        ):
            terms.setdefault(e, []).append(x)
    return {e: sum(t) for e, t in terms.items()}


def unit_ranked(u: Unit, qb: dict[int, float], judged: set[int], pool: Pool, k1: float, b: float) -> list[int]:
    """A word's unjudged events by the word's and the question's BM25, best first (ties: the earlier event)."""
    keep = np.fromiter((int(e) not in judged for e in u.events.tolist()), bool, len(u.events))
    ev, c = u.events[keep], u.counts[keep].astype(np.float64)
    if not len(ev):
        return []
    ln = (pool.off[ev + 1] - pool.off[ev]).astype(np.float64)
    s = u.idf * saturate(c, ln, pool.avglen, k1, b) + np.fromiter(
        (qb.get(e, 0.0) for e in ev.tolist()), np.float64, len(ev)
    )
    return ev[np.lexsort((ev, -s))].tolist()


def expand(
    activated: list[tuple[int, float]],
    units: dict[int, Unit],
    qb: dict[int, float],
    judged: set[int],
    pool: Pool,
    N: int,
    k1: float,
    b: float,
) -> list[int]:
    """SAG2's expansion: the activated words' ranked events interleaved rank by rank, up to N new events."""
    lists = [unit_ranked(units[c], qb, judged, pool, k1, b) for c, _ in activated]
    out, seen, r = [], set(), 0
    while len(out) < N and any(r < len(x) for x in lists):
        for x in lists:
            if r < len(x) and x[r] not in seen:
                seen.add(x[r])
                out.append(x[r])
                if len(out) == N:
                    break
        r += 1
    return out
