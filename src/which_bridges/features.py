"""The head's 28 features of a candidate event, in the seven groups of the paper's Appendix."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .pool import Pool
from .text import stamp, time_left
from .words import Unit, WordIndex, count_in, question_bm25, saturate, seed_weights, term_counts, unit_ranked

GROUPS = {
    "words": (
        "n_units",
        "max_act",
        "sum_act",
        "best_act_rank",
        "max_idf",
        "sum_idf",
        "max_cnt",
        "sum_cnt",
        "unit_bm25",
        "in_unit_rank",
    ),
    "seed": ("seed_w", "seed_g", "seed_rank", "n_seeds"),
    "question": ("q_bm25",),
    "position": ("dt_seed", "win1", "win2", "win4", "win8"),
    "length": ("len",),
    "phrases": ("ph2_seed", "ph3_seed", "ph2_q", "ph3_q"),
    "embedder": ("tq_cos", "ts_max", "ts_mean"),
}
FEATURES = (
    "n_units",
    "max_act",
    "sum_act",
    "best_act_rank",
    "max_idf",
    "sum_idf",
    "max_cnt",
    "sum_cnt",
    "unit_bm25",
    "q_bm25",
    "in_unit_rank",
    "seed_w",
    "seed_g",
    "seed_rank",
    "n_seeds",
    "len",
    "dt_seed",
    "win1",
    "win2",
    "win4",
    "win8",
    "tq_cos",
    "ts_max",
    "ts_mean",
    "ph2_seed",
    "ph3_seed",
    "ph2_q",
    "ph3_q",
)
POSITION, EMBEDDER, PHRASES = GROUPS["position"], GROUPS["embedder"], GROUPS["phrases"]

# Which distance the five position features read.
#   corpus   to the nearest seed over the pool's file order. A question's passages, gold and distractors, sit side by
#            side in these pools, so this partly reads which passages were filed together;
#   passage  inside a seed's own passage only, capped at CAP when no seed is in the candidate's passage: the order of
#            the passages does not matter.
LAYOUTS = ("corpus", "passage")
CAP = 50


def position_features(
    ev: np.ndarray, seeds: np.ndarray, passage: np.ndarray, layout: str, place: np.ndarray | None = None
) -> np.ndarray:
    """[n, 5] POSITION. place: each event's position when the passages are stored in another order."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r}: one of {LAYOUTS}")
    at = np.arange(len(passage)) if place is None else place
    ev, seeds = np.asarray(ev, np.int64), np.asarray(seeds, np.int64)
    d = np.abs(at[ev][:, None] - at[seeds][None, :])
    if layout == "passage":
        d = np.minimum(np.where(passage[ev][:, None] == passage[seeds][None, :], d, CAP), CAP)
    d = d.min(axis=1)
    return np.column_stack([np.log1p(d)] + [(d <= w).astype(np.float64) for w in (1, 2, 4, 8)])


def shuffled_place(passage: np.ndarray, seed: int) -> np.ndarray:
    """Every event's position after the passages (kept whole) are put in a random order."""
    ids, inv = np.unique(passage, return_inverse=True)
    order = np.lexsort((np.arange(len(passage)), np.random.default_rng(seed).permutation(len(ids))[inv]))
    place = np.empty(len(passage), np.int64)
    place[order] = np.arange(len(passage))
    return place


def candidate_features(
    units: dict[int, Unit],
    act: list[tuple[int, float]],
    seeds: list[int],
    logit: dict[int, float],
    order: list[int],
    seed_of: np.ndarray,
    q_units: dict[int, Unit],
    judged: set[int],
    pool: Pool,
    k1: float,
    b: float,
    layout: str = "corpus",
    place: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(events, [n, 28] features) of every unjudged event that a word of `act` reaches. `order`: the last pool, best
    first. The embedder and phrase columns are left at 0 for TextFeatures to fill."""
    w, g = seed_weights(seeds, logit, q_units)
    seed_rank = {e: k for k, e in enumerate(order)}
    qb = question_bm25(q_units, pool, k1, b)
    agg: dict[int, dict] = {}
    for rk, (c, a) in enumerate(act):
        u = units[c]
        tf = term_counts(u, seed_of)
        best = max(tf, key=lambda d: (w[d] * (1 + math.log(tf[d])) * (1 + g[d]), -d))  # the seed behind the activation
        for pos, e in enumerate(unit_ranked(u, qb, judged, pool, k1, b)):
            cnt = count_in(u, e)
            s = agg.setdefault(
                e,
                {
                    "n": 0,
                    "max_act": 0.0,
                    "sum_act": 0.0,
                    "rank": rk,
                    "max_idf": 0.0,
                    "sum_idf": 0.0,
                    "max_cnt": 0,
                    "sum_cnt": 0,
                    "bm25": 0.0,
                    "pos": pos,
                    "best": best,
                    "seeds": set(),
                },
            )
            s["n"] += 1
            s["sum_act"] += a
            s["sum_idf"] += u.idf
            s["sum_cnt"] += cnt
            s["max_idf"] = max(s["max_idf"], u.idf)
            s["max_cnt"] = max(s["max_cnt"], cnt)
            s["bm25"] = max(s["bm25"], u.idf * float(saturate(np.float64(cnt), pool.length(e), pool.avglen, k1, b)))
            s["rank"] = min(s["rank"], rk)
            s["pos"] = min(s["pos"], pos)
            s["seeds"] |= set(tf)
            if a > s["max_act"]:
                s["max_act"], s["best"] = a, best
    evs = np.array(sorted(agg), dtype=np.int64)
    F = np.zeros((len(evs), len(FEATURES)), np.float32)
    for i, e in enumerate(evs.tolist()):
        s, d = agg[e], agg[e]["best"]
        F[i, :16] = (
            math.log1p(s["n"]),
            s["max_act"],
            s["sum_act"],
            math.log1p(s["rank"]),
            s["max_idf"],
            s["sum_idf"],
            math.log1p(s["max_cnt"]),
            math.log1p(s["sum_cnt"]),
            s["bm25"],
            qb.get(e, 0.0),
            math.log1p(s["pos"]),
            w[d],
            g[d],
            math.log1p(seed_rank.get(d, len(order))),
            len(s["seeds"]),
            math.log1p(pool.length(e)),
        )
    if len(evs):
        F[:, 16:21] = position_features(evs, np.array(seeds, np.int64), pool.passage, layout, place)
    return evs, F


# --- phrases and the embedder -----------------------------------------------------------------------------------------


def ngram_table(seqs: list[np.ndarray], idf: np.ndarray, n: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """(sorted keys, idf sums) of the word n-grams inside each sequence; an n-gram of hubs only (idf sum 0) is left
    out."""
    ks, vs = [], []
    for q in seqs:
        q = np.asarray(q, np.int64)
        if len(q) < n:
            continue
        m = len(q) - n + 1
        key, val = np.zeros(m, np.int64), np.zeros(m, np.float64)
        for j in range(n):
            key, val = key * W + q[j : m + j], val + idf[q[j : m + j]]
        ks.append(key[val > 0])
        vs.append(val[val > 0])
    if not ks:
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    k, first = np.unique(np.concatenate(ks), return_index=True)
    return k, np.concatenate(vs)[first]


def phrase_best(
    words: WordIndex, pool: Pool, evs: np.ndarray, table: tuple[np.ndarray, np.ndarray], n: int
) -> np.ndarray:
    """[len(evs)]: the best idf sum of an n-gram of the table found as adjacent words in each event (0 when none)."""
    out = np.zeros(len(evs), np.float32)
    K, V = table
    if not len(K) or not len(evs):
        return out
    evs = np.asarray(evs, np.int64)
    lo, hi = np.searchsorted(words.occ_tok, pool.off[evs]), np.searchsorted(words.occ_tok, pool.off[evs + 1])
    lens = hi - lo
    tot = int(lens.sum())
    if tot < n:
        return out
    seq = words.occ_word[np.repeat(lo - (np.cumsum(lens) - lens), lens) + np.arange(tot)]
    pos = np.repeat(np.arange(len(evs)), lens)
    m, W = tot - n + 1, len(words.vocab)
    key = np.zeros(m, np.int64)
    for j in range(n):
        key = key * W + seq[j : j + m]
    at = np.minimum(np.searchsorted(K, key), len(K) - 1)
    hit = (pos[:m] == pos[n - 1 :]) & (K[at] == key)
    np.maximum.at(out, pos[:m][hit], V[at[hit]].astype(np.float32))
    return out


class TextFeatures:
    """The embedder and phrase columns. The events' embeddings (each event's tokens decoded to text) are computed once
    per pool and cached in `cache` (events.npy, meta.json with a checksum of the pool). dense=False: no embedder is
    loaded and its three columns stay 0, for a head fitted without them."""

    def __init__(
        self, pool: Pool, words: WordIndex, cache: Path | None = None, decode=None, embedder=None, dense: bool = True
    ):
        self.pool, self.words, self.dense, self.V, self.embedder = pool, words, bool(dense), None, embedder
        if not self.dense:
            return
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        sig = {"E": pool.E, "tokens": len(pool.ids), "checksum": int(np.asarray(pool.ids, np.int64)[::97].sum())}
        f, meta = cache / "events.npy", cache / "meta.json"
        if f.exists() and meta.exists():
            have = json.loads(meta.read_text())
            if {k: have.get(k) for k in sig} != sig:
                raise SystemExit(f"{cache}: the embeddings of another pool; give another --embeddings folder")
            stamp(f"event embeddings: {f}")
        else:
            t0, parts, step = time.perf_counter(), [], 2048
            for a in range(0, pool.E, step):
                texts = [decode(pool.tokens(e)) for e in range(a, min(a + step, pool.E))]
                parts.append(embedder.embed([t if t.strip() else " " for t in texts]))
                stamp(f"event embeddings: {time_left(min(a + step, pool.E), pool.E, t0)}")
            np.save(f, np.concatenate(parts).astype(np.float16))
            meta.write_text(json.dumps(sig))
        self.V = np.load(f).astype(np.float32)

    def question(self, text: str) -> np.ndarray | None:
        if not self.dense:
            return None
        return self.embedder.embed([text], query=True)[0].astype(np.float16).astype(np.float32)

    def fill(
        self, F: np.ndarray, evs: np.ndarray, seeds: list[int], q_vec: np.ndarray | None, q_seq: np.ndarray
    ) -> None:
        """Writes the embedder and phrase columns of candidate_features' F in place."""
        if not len(evs):
            return
        c = {n: i for i, n in enumerate(FEATURES)}
        if self.dense:
            Ve = self.V[evs]
            F[:, c["tq_cos"]] = Ve @ q_vec
            if seeds:
                S = Ve @ self.V[np.asarray(seeds, np.int64)].T
                F[:, c["ts_max"]], F[:, c["ts_mean"]] = S.max(axis=1), S.mean(axis=1)
        w, W = self.words, len(self.words.vocab)
        seed_seqs = [w.event_seq(self.pool, d) for d in seeds]
        for name, seqs, n in (
            ("ph2_seed", seed_seqs, 2),
            ("ph3_seed", seed_seqs, 3),
            ("ph2_q", [q_seq], 2),
            ("ph3_q", [q_seq], 3),
        ):
            F[:, c[name]] = phrase_best(w, self.pool, evs, ngram_table(seqs, w.idf, n, W), n)


def design(X: np.ndarray) -> np.ndarray:
    """The head's inputs: the features raw and z-scored within this candidate list (one question and round)."""
    if len(X) == 0:
        return np.zeros((0, 2 * X.shape[1]))
    X = np.asarray(X, np.float64)
    sd = X.std(axis=0)
    return np.hstack([X, (X - X.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)])
