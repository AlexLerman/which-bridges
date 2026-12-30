"""The bridge head: a class-balanced logistic regression over design() of a round's candidates (56 weights for 28
features), its fit, and the untrained rank fusions that can take its place.

A saved head is an npz: `names` (its features, by name), `position` (the layout its position features were fitted with,
features.LAYOUTS; a head without the key reads the file order, "corpus"), `ids` and `fold` (the training questions), and
for each model f0..f4 (one per fold) and `full`: mean, scale, coef, intercept. The loop reads the layout from the head,
so swapping one head file for another changes both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import EMBEDDER, FEATURES, LAYOUTS, PHRASES, POSITION, design, position_features
from .measures import paired_ci
from .text import stamp


class BridgeHead:
    """A question the head was fitted on is scored by the fold model that did not see it; any other question by the
    model fitted on all of them."""

    def __init__(self, path: Path | str):
        z = np.load(path, allow_pickle=False)
        self.path, self.names = str(path), [str(x) for x in z["names"]]
        bad = [n for n in self.names if n not in FEATURES]
        if bad:
            raise ValueError(f"{path}: unknown features {bad}")
        self.layout = str(z["position"]) if "position" in z.files else "corpus"
        if self.layout not in LAYOUTS:
            raise ValueError(f"{path}: position layout {self.layout!r} is not one of {LAYOUTS}")
        self.cols = np.array([FEATURES.index(n) for n in self.names], np.int64)
        self.fold = {str(q): int(k) for q, k in zip(z["ids"], z["fold"])}
        self.models = {
            key: (z[f"{key}_mean"], z[f"{key}_scale"], z[f"{key}_coef"], float(z[f"{key}_intercept"]))
            for key in [f"f{k}" for k in sorted(set(self.fold.values()))] + ["full"]
        }
        self.dense = bool(set(self.names) & set(EMBEDDER))
        self.phrases = bool(set(self.names) & set(PHRASES))

    def model_for(self, qid: str) -> str:
        k = self.fold.get(str(qid))
        return "full" if k is None else f"f{k}"

    def score(self, qid: str, F: np.ndarray) -> np.ndarray:
        mean, scale, coef, b0 = self.models[self.model_for(qid)]
        return ((design(F[:, self.cols]) - mean) / scale) @ coef + b0


class FusionHead:
    """The head's place with no training: every candidate is ranked by each signal, and the reciprocal ranks 1 / (60 +
    rank) are summed. Distance (its log, ascending) and the seed's weight tie often, so where they are used tied
    candidates share their mean rank; else a tie goes to the earlier event. The two were added on MuSiQue training
    questions (check-models)."""

    WORDS = (("max_act",), ("unit_bm25", "q_bm25"))  # word activation, BM25
    DENSE = (("tq_cos",), ("ts_max",))  # the question's and the best seed's cosine
    SEED = (("dt_seed",), ("seed_w",))  # distance to the nearest seed, the best seed's judged weight
    SIGNALS = {
        "fusion:4": WORDS + DENSE,
        "fusion:6": WORDS + DENSE + SEED,
        "fusion:words": WORDS,
        "fusion:no_embedder": WORDS + SEED,
    }
    layout, phrases = "corpus", False

    def __init__(self, name: str):
        if name not in self.SIGNALS:
            raise SystemExit(f"--head {name}: the untrained fusions are {', '.join(self.SIGNALS)}")
        self.path, self.signals = name, self.SIGNALS[name]
        self.dense = bool({f for s in self.signals for f in s} & set(EMBEDDER))

    def score(self, qid: str, F: np.ndarray) -> np.ndarray:
        return fuse_ranks(F, FEATURES, self.signals, mean_ties=("dt_seed",) in self.signals)


def fuse_ranks(X: np.ndarray, names, signals, mean_ties: bool, k: int = 60) -> np.ndarray:
    """The reciprocal ranks of each signal (a sum of features; higher is better, except a distance), summed. X's rows
    are the candidates in corpus order."""
    out = np.zeros(len(X))
    for signal in signals:
        s = sum(X[:, list(names).index(f)] for f in signal).astype(np.float64)
        s = -s if signal == ("dt_seed",) else s
        if mean_ties:
            _, inv, n = np.unique(-s, return_inverse=True, return_counts=True)
            rank = (np.cumsum(n) - (n - 1) / 2)[inv]
        else:
            rank = np.empty(len(X))
            rank[np.argsort(-s, kind="stable")] = np.arange(1, len(X) + 1)
        out += 1 / (k + rank)
    return out


def load_head(spec: str | Path) -> BridgeHead | FusionHead:
    """heads/X.npz, or fusion:NAME."""
    return FusionHead(str(spec)) if str(spec).startswith("fusion:") else BridgeHead(spec)


def head_pick(evs: np.ndarray, scores: np.ndarray, N: int) -> list[int]:
    """The N best events (ties: the earlier event)."""
    return [int(evs[j]) for j in np.lexsort((evs, -scores))[:N]]


# --- the candidates of a loop (loop.py run --dump-candidates) ---------------------------------------------------------


def load_dump(dump: Path) -> tuple[list[str], list[dict]]:
    """(feature names, one record per question and round: ev, X, hop (the open hop an event answers, else -1), new (the
    round's own new events), open, seeds)."""
    names = json.loads((Path(dump) / "features.json").read_text())
    out = []
    for f in sorted(Path(dump).glob("*.npz")):
        z = np.load(f)
        for r in (1, 2):
            if f"r{r}_ev" in z:
                out.append(
                    {
                        "id": f.stem,
                        "round": r,
                        "ev": z[f"r{r}_ev"],
                        "X": z[f"r{r}_X"].astype(np.float64),
                        "hop": z[f"r{r}_hop"],
                        "new": z[f"r{r}_new"].tolist(),
                        "open": z[f"r{r}_open"].tolist(),
                        "seeds": z[f"r{r}_seeds"] if f"r{r}_seeds" in z else None,
                    }
                )
    if not out:
        raise SystemExit(f"{dump}: no candidates")
    return names, out


def seeds_from_loop(recs: list[dict], loop: Path) -> None:
    """Fills records without seeds from the dump's own loop.jsonl."""
    rows = {r["id"]: r for r in map(json.loads, Path(loop).read_text().splitlines())}
    for r in recs:
        if r["seeds"] is None:
            r["seeds"] = (
                np.array(rows[r["id"]]["rounds"][r["round"]]["seeds"], np.int64)
                if len(r["ev"])
                else np.zeros(0, np.int64)
            )


def keep_features(names: list[str], recs: list[dict], want: list[str]) -> list[str]:
    missing = [n for n in want if n not in names]
    if missing:
        raise SystemExit(f"the dump lacks {missing}")
    cols = [names.index(n) for n in want]
    for r in recs:
        r["X"] = r["X"][:, cols]
    return list(want)


def set_layout(names: list[str], recs: list[dict], passage: np.ndarray, layout: str) -> None:
    """Rewrites the position columns for a layout, from the events and seeds. The dump's own columns must come out again
    under one of the layouts, so a dump read with the wrong pool stops here."""
    pc = [names.index(n) for n in POSITION]
    for r in recs:
        if len(r["ev"]):
            same = any(
                np.abs(position_features(r["ev"], r["seeds"], passage, lay) - r["X"][:, pc]).max() < 1e-4
                for lay in LAYOUTS
            )
            if not same:
                raise SystemExit(
                    f"{r['id']} round {r['round']}: the dump's position features do not come out again (another pool?)"
                )
            r["X"][:, pc] = position_features(r["ev"], r["seeds"], passage, layout)


def folds(ids: list[str], k: int = 5) -> dict[str, int]:
    """Question -> fold: the sorted ids shuffled with seed 0, every k-th to a fold."""
    qs = sorted(set(ids))
    np.random.default_rng(0).shuffle(qs)
    return {q: i % k for i, q in enumerate(qs)}


def reach(rec: dict, ranking: list[int], n: int) -> int:
    """Open hops with an answer event among the first n."""
    hop = dict(zip(rec["ev"].tolist(), rec["hop"].tolist()))
    return len({hop[e] for e in set(ranking[:n]) if hop.get(e, -1) >= 0})


# --- fit --------------------------------------------------------------------------------------------------------------


def logistic(X: np.ndarray, y: np.ndarray, C: float) -> tuple[np.ndarray, float]:
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y)
    return m.coef_[0].astype(np.float64), float(m.intercept_[0])


def fit_model(X: np.ndarray, y: np.ndarray, C: float) -> dict:
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X)
    coef, b0 = logistic(sc.transform(X), y, C)
    return {"mean": sc.mean_, "scale": sc.scale_, "coef": coef, "intercept": np.float64(b0)}


def fit_head(names: list[str], recs: list[dict], layout: str, C: float, path: Path) -> BridgeHead:
    """Five fold models and the full one, saved to `path`."""
    fold = folds([r["id"] for r in recs])
    used = [(r["id"], design(r["X"]), (r["hop"] >= 0).astype(int)) for r in recs if len(r["ev"])]
    out = {}
    for key, part in [(f"f{k}", [u for u in used if fold[u[0]] != k]) for k in range(5)] + [("full", used)]:
        m = fit_model(np.vstack([d for _, d, _ in part]), np.concatenate([y for _, _, y in part]), C)
        out.update({f"{key}_{n}": v for n, v in m.items()})
        stamp(f"fitted {key} on {len({u[0] for u in part})} questions")
    qs = sorted(fold)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        names=np.array(names),
        position=np.array(layout),
        ids=np.array(qs),
        fold=np.array([fold[q] for q in qs]),
        **out,
    )
    return BridgeHead(path)


ALONE = {
    "question match alone (embedder)": ("tq_cos",),
    "word activation alone": ("max_act",),
    "seed match alone (embedder)": ("ts_max",),
    "BM25 over all candidates": ("unit_bm25", "q_bm25"),
}


def report(head: BridgeHead, names: list[str], recs: list[dict]) -> tuple[str, list[dict]]:
    """The fit's read-out: open hops with an answer event in the first N, out of fold, against the loop's own events."""
    NS = {1: (20, 50, 100, 200, 500), 2: (20, 50, 100)}
    F = [FEATURES.index(n) for n in names]
    lines, rows = (
        [
            f"# Bridge head ({len({r['id'] for r in recs})} training questions, out of fold; position: {head.layout})",
            "",
        ],
        [],
    )
    for rd in (1, 2):
        rs = [r for r in recs if r["round"] == rd]
        if not rs:
            continue
        ranked = []
        for r in rs:
            X = np.zeros((len(r["ev"]), len(FEATURES)))
            X[:, F] = r["X"]
            s = head.score(r["id"], X) if len(X) else np.zeros(0)
            o = np.lexsort((r["ev"], -s))
            ranked.append([int(r["ev"][j]) for j in o])
            rows.append(
                {
                    "id": r["id"],
                    "round": rd,
                    "head": [[int(r["ev"][j]), round(float(s[j]), 4)] for j in o[:100]],
                    "loop": r["new"],
                }
            )
        lines += [
            f"## Round {rd}: {sum(len(r['open']) for r in rs)} open hops, "
            f"{sum(len({h for h in r['hop'].tolist() if h >= 0}) for r in rs)} with a candidate",
            "",
            "| ranking | " + " | ".join(f"@{n}" for n in NS[rd]) + " |",
            "| --- |" + " --- |" * len(NS[rd]),
            f"| the loop's new events ({int(np.median([len(r['new']) for r in rs]))}) | "
            + str(sum(reach(r, r["new"], len(r["new"])) for r in rs))
            + " |"
            + " |" * (len(NS[rd]) - 1),
            "| head | " + " | ".join(str(sum(reach(r, x, n) for r, x in zip(rs, ranked))) for n in NS[rd]) + " |",
        ]
        for what, cols in ALONE.items():
            if set(cols) <= set(names):
                c = [names.index(f) for f in cols]
                alone = [r["ev"][np.lexsort((r["ev"], -r["X"][:, c].sum(axis=1)))].tolist() for r in rs]
                lines.append(
                    f"| {what} | "
                    + " | ".join(str(sum(reach(r, x, n) for r, x in zip(rs, alone))) for n in NS[rd])
                    + " |"
                )
        lines.append("")
        N = 100 if rd == 1 else 20
        d = [float(reach(r, x, N) - reach(r, r["new"], len(r["new"]))) for r, x in zip(rs, ranked)]
        lo, hi = paired_ci(d)
        lines += [f"head@{N} - loop: {np.mean(d):+.3f} hops a question [{lo:+.3f}, {hi:+.3f}]", ""]
    coef = head.models["full"][2]
    top = sorted(zip(coef, list(names) + [f"z_{n}" for n in names]), key=lambda x: -abs(x[0]))[:12]
    lines += ["Largest standardized weights (full fit): " + ", ".join(f"{n} {c:+.3f}" for c, n in top)]
    return "\n".join(lines) + "\n", rows


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--dump", type=Path, required=True, help="loop --dump-candidates DIR on the training questions")
    ap.add_argument("--pool", type=Path, required=True, help="the dump's pool.npz")
    ap.add_argument("--loop", type=Path, help="the dump's loop.jsonl (only for dumps that hold no seeds)")
    ap.add_argument("--out", type=Path, required=True, help="the head (.npz); its read-out goes beside it (.md)")
    ap.add_argument(
        "--position",
        choices=LAYOUTS,
        default="passage",
        help="the position features' distance: passage (order-free, default) or corpus (the pool's file order)",
    )
    ap.add_argument(
        "--drop", default="", help="features left out, comma-separated (e.g. tq_cos,ts_max,ts_mean: no embedder)"
    )
    ap.add_argument("--C", type=float, default=1e-5)


def main(a: argparse.Namespace) -> None:
    from .pool import Pool

    names, recs = load_dump(a.dump)
    if a.loop:
        seeds_from_loop(recs, a.loop)
    drop = {x for x in a.drop.split(",") if x}
    if drop - set(FEATURES):
        raise SystemExit(f"--drop: unknown {sorted(drop - set(FEATURES))}")
    zero = {n for n in EMBEDDER + PHRASES if n in names and not any(np.any(r["X"][:, names.index(n)]) for r in recs)}
    if zero - drop:
        stamp(f"left out, 0 in every candidate of this dump: {','.join(sorted(zero - drop))}")
    keep_all = [n for n in FEATURES if n in names]
    names = keep_features(names, recs, keep_all)
    set_layout(names, recs, Pool(a.pool).passage, a.position)
    names = keep_features(names, recs, [n for n in FEATURES if n not in drop | zero])
    head = fit_head(names, recs, a.position, a.C, a.out)
    text, rows = report(head, names, recs)
    a.out.with_suffix(".md").write_text(text)
    a.out.with_suffix(".rankings.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(text)
