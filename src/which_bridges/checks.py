"""Four checks of the head on the training candidates and pools (CPU).

  groups      each feature group left out or alone, one scaling only, and fewer training questions, refit;
  models      other ways to combine the features: untrained rank fusions, boosted trees, a small neural network;
  layout      does the head read the pool's file order? The head fitted on it scored with the passages shuffled, refits
              on the shuffled order, with the order-free position features and with none;
  pool-order  how close a question's gold passages sit in a pool, and where the hops only the head's loop judged stood.
All out of fold over the head's own five folds. Read-out: open hops with an answer event in the first N (the loop's
budgets: 100 in round 1, 20 in round 2). They describe the head; no head is chosen by them."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import read_rows
from .features import FEATURES, GROUPS, LAYOUTS, POSITION, design, position_features, shuffled_place
from .head import FusionHead, folds, fuse_ranks, keep_features, load_dump, logistic, reach, seeds_from_loop, set_layout
from .measures import paired_ci, read_loop
from .pool import Pool
from .text import stamp

READ = (("r1@20", 1, 20), ("r1@100", 1, 100), ("r2@20", 2, 20))
SIZES = (5, 10, 20, 40, 80)


def moments(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = X.std(axis=0, dtype=np.float64)
    return X.mean(axis=0, dtype=np.float64), np.where(sd > 1e-9, sd, 1.0)


def fit_scorer(parts: list[np.ndarray], y: np.ndarray, C: float):
    X = np.vstack(parts)
    mean, sd = moments(X)
    X -= mean.astype(np.float32)
    X /= sd.astype(np.float32)
    coef, b0 = logistic(X, y, C)
    return lambda D: ((D.astype(np.float64) - mean) / sd) @ coef + b0


def load(a: argparse.Namespace, layout: str) -> tuple[list[str], list[dict], np.ndarray, dict[str, int]]:
    names, recs = load_dump(a.dump)
    if a.loop:
        seeds_from_loop(recs, a.loop)
    names = keep_features(names, recs, [n for n in FEATURES])
    passage = Pool(a.pool).passage
    set_layout(names, recs, passage, layout)
    fold = folds([r["id"] for r in recs])
    for r in recs:
        r["D"], r["y"] = design(r["X"]).astype(np.float32), (r["hop"] >= 0).astype(np.int8)
    return names, recs, passage, fold


class Ranks:
    """Each arm's out-of-fold rankings (one per draw or shuffle) and their read-out."""

    def __init__(self, recs: list[dict]):
        self.by = {(r["id"], r["round"]): r for r in recs}
        self.ranks: dict[str, dict] = {}

    def add(self, arm: str, r: dict, score: np.ndarray) -> None:
        o = np.lexsort((r["ev"], -score))[:100]
        self.ranks.setdefault(arm, {}).setdefault((r["id"], r["round"]), []).append(r["ev"][o].tolist())

    def table(self) -> str:
        loop = {
            k: {q: float(reach(r, r["new"], len(r["new"]))) for (q, d), r in self.by.items() if d == rd}
            for k, rd, _ in READ
        }
        val = {
            arm: {
                k: {
                    q: float(np.mean([reach(self.by[(q, d)], x, n) for x in xs]))
                    for (q, d), xs in rk.items()
                    if d == rd
                }
                for k, rd, n in READ
            }
            for arm, rk in self.ranks.items()
        }
        base = next(iter(val))

        def vs(x: dict, b: dict) -> str:
            d = [x.get(q, 0.0) - b[q] for q in sorted(b)]
            lo, hi = paired_ci(d)
            return f"{np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]"

        L = [
            f"The loop's own new events: {sum(loop['r1@100'].values()):.0f} open hops in round 1, "
            f"{sum(loop['r2@20'].values()):.0f} in round 2. Differences in hops a question, 95% paired bootstrap.",
            "",
            f"| head | r1@20 | r1@100 | r2@20 | r1@100 - loop | r1@100 - {base} |",
            "| --- |" + " --- |" * 5,
        ]
        L += [
            f"| {arm} | "
            + " | ".join(f"{sum(v[k].values()):.1f}" for k, _, _ in READ)
            + f" | {vs(v['r1@100'], loop['r1@100'])} | "
            f"{vs(v['r1@100'], val[base]['r1@100'])} |"
            for arm, v in val.items()
        ]
        return "\n".join(L) + "\n"


def main_groups(a: argparse.Namespace) -> None:
    names, recs, _, fold = load(a, a.position)
    n, every = len(names), set(names)

    def cols(keep, raw=True, z=True):
        return np.array(
            [i for i, f in enumerate(names) if raw and f in keep]
            + [i + n for i, f in enumerate(names) if z and f in keep]
        )

    arms = {
        "all": cols(every),
        **{f"- {g}": cols(every - set(f)) for g, f in GROUPS.items()},
        **{f"{g} only": cols(set(f)) for g, f in GROUPS.items()},
        "raw only": cols(every, z=False),
        "z only": cols(every, raw=False),
    }
    arms = {arm: c for arm, c in arms.items() if len(c)}  # a group left out of the dump has no arm of its own
    recs = [r for r in recs if len(r["ev"])]
    out = Ranks(recs)
    for k in range(5):
        tr, te = [r for r in recs if fold[r["id"]] != k], [r for r in recs if fold[r["id"]] == k]
        y = np.concatenate([r["y"] for r in tr])
        for arm, c in arms.items():
            f = fit_scorer([r["D"][:, c] for r in tr], y, a.C)
            for r in te:
                out.add(arm, r, f(r["D"][:, c]))
        stamp(f"fold {k + 1}/5: {len(arms)} groups")
        qs = sorted({r["id"] for r in tr})
        for size in [s for s in SIZES if s <= len(qs)]:
            for d in range(a.draws):
                pick = set(np.random.default_rng([k, size, d]).choice(qs, size, replace=False).tolist())
                sub = [r for r in tr if r["id"] in pick]
                y = np.concatenate([r["y"] for r in sub])
                if not y.any():
                    raise SystemExit(
                        f"draw {d} of {size} questions holds no gold candidate: too few questions for this check"
                    )
                f = fit_scorer([r["D"] for r in sub], y, a.C)
                for r in te:
                    out.add(f"{size} questions", r, f(r["D"]))
        stamp(f"fold {k + 1}/5: training sizes")
    write(a.out, f"# Feature groups and training size (position: {a.position})\n\n" + out.table())


def main_models(a: argparse.Namespace) -> None:
    """Settings fixed in advance, none tuned. The trees and the network are trained on every positive and a random 10%
    of the other candidates; `head, 10% sample` is the logistic regression on that sample."""
    import warnings

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier

    warnings.filterwarnings("ignore", module="sklearn")
    names, recs, _, fold = load(a, a.position)
    ids, recs = sorted(fold), [r for r in recs if len(r["ev"])]
    S = FusionHead.SIGNALS
    phrases = (("ph2_q", "ph3_q"), ("ph2_seed", "ph3_seed"))
    fusions = {
        "4 signals fused": (S["fusion:4"], False),
        "6 signals fused": (S["fusion:6"], True),
        "6 signals + phrases fused": (S["fusion:6"] + phrases, True),
        "activation and BM25 fused": (S["fusion:words"], False),
        "+ distance and seed weight": (S["fusion:no_embedder"], True),
        "+ phrases": (S["fusion:no_embedder"] + phrases, True),
    }
    fusions = {arm: x for arm, x in fusions.items() if all(f in names for s in x[0] for f in s)}
    out = Ranks(recs)
    out.ranks["head"] = {}  # the table's first row
    for r in recs:
        rng = np.random.default_rng([ids.index(r["id"]), r["round"]])
        r["s"], X = (r["y"] == 1) | (rng.random(len(r["y"])) < 0.1), r.pop("X")
        for arm, (signals, ties) in fusions.items():
            out.add(arm, r, fuse_ranks(X, names, signals, ties))
    trees = {
        "boosted trees, small": dict(max_iter=200, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10.0),
        "boosted trees, defaults": {},
    }
    for k in range(5):
        tr, te = [r for r in recs if fold[r["id"]] != k], [r for r in recs if fold[r["id"]] == k]
        head = fit_scorer([r["D"] for r in tr], np.concatenate([r["y"] for r in tr]), a.C)
        X, y = np.vstack([r["D"][r["s"]] for r in tr]), np.concatenate([r["y"][r["s"]] for r in tr])
        # scikit-learn's C multiplies the summed loss: a tenth of the rows, ten times the C
        models = {"head, 10% sample": fit_scorer([X.copy()], y, 10 * a.C)}
        mean, sd = moments(X)
        X = ((X - mean) / sd).astype(np.float32)

        def Z(D, m=mean, s=sd):
            return ((D.astype(np.float64) - m) / s).astype(np.float32)

        for arm, kw in trees.items():
            t = HistGradientBoostingClassifier(class_weight="balanced", random_state=0, early_stopping=False, **kw).fit(
                X, y
            )
            models[arm] = lambda D, t=t, Z=Z: t.decision_function(Z(D))
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        pick = np.concatenate([neg, np.random.default_rng(k).choice(pos, len(neg))])  # positives repeated to balance
        nets = [
            MLPClassifier((32,), alpha=1e-2, max_iter=20, batch_size=1024, random_state=s).fit(X[pick], y[pick])
            for s in range(3)
        ]

        def network(D: np.ndarray, nets=nets, Z=Z) -> np.ndarray:
            p = np.clip([m.predict_proba(Z(D))[:, 1].astype(np.float64) for m in nets], 1e-12, 1 - 1e-12)
            return (np.log(p) - np.log1p(-p)).mean(0)

        models["neural network"] = network
        for r in te:
            out.add("head", r, head(r["D"]))
            for arm, f in models.items():
                out.add(arm, r, f(r["D"]))
        stamp(f"fold {k + 1}/5")
    write(a.out, f"# Other ways to combine the features (position: {a.position})\n\n" + out.table())


def main_layout(a: argparse.Namespace) -> None:
    names, recs, passage, fold = load(a, "corpus")
    pos = np.array([names.index(f) for f in POSITION])
    pos = np.concatenate([pos, pos + len(names)])
    rest = np.setdiff1d(np.arange(2 * len(names)), pos)
    recs = [r for r in recs if len(r["ev"])]
    shuffles = [f"shuffle{s}" for s in range(3)]
    views = {
        "corpus": ("corpus", None),
        "passage": ("passage", None),
        **{v: ("corpus", shuffled_place(passage, s)) for s, v in enumerate(shuffles)},
    }
    for r in recs:
        r["P"] = {
            v: design(position_features(r["ev"], r["seeds"], passage, *x)).astype(np.float32) for v, x in views.items()
        }

    def view(r: dict, v: str) -> np.ndarray:
        if v == "none":
            return r["D"][:, rest]
        X = r["D"].copy()
        X[:, pos] = r["P"][v]
        return X

    plan = [
        ("corpus", [("file order", "corpus")] + [("file order, scored on shuffled passages", s) for s in shuffles]),
        ("passage", [("order-free", "passage")]),
        ("none", [("no position", "none")]),
    ] + [(s, [("refit on shuffled passages", s)]) for s in shuffles]
    out = Ranks(recs)
    for k in range(5):
        tr, te = [r for r in recs if fold[r["id"]] != k], [r for r in recs if fold[r["id"]] == k]
        y = np.concatenate([r["y"] for r in tr])
        for fv, tests in plan:
            f = fit_scorer([view(r, fv) for r in tr], y, a.C)
            for arm, sv in tests:
                for r in te:
                    out.add(arm, r, f(view(r, sv)))
        stamp(f"fold {k + 1}/5")
    write(a.out, "# The head and the pool's file order\n\n" + out.table())


def gold_gaps(rows: list[dict]) -> np.ndarray:
    """Each gold passage's distance, in passages, to the nearest other gold passage of its question."""
    gap = []
    for r in rows:
        c = sorted(set(r["chain"]))
        gap += [min(abs(x - y) for y in c if y != x) for x in c if len(c) > 1]
    return np.array(gap)


def found_where(head: dict[str, dict], base: dict[str, dict], passage: np.ndarray, near: int = 20) -> dict[str, int]:
    """The hops only the head's loop judged, by where the answer event stood against the seeds of the round that found
    it."""
    out = {"a seed's passage": 0, "another passage, near": 0, "farther": 0}
    for q, r in head.items():
        judged = {e for x in base[q]["rounds"] for e in x["pool"]}
        for g in r["ev_gold"]:
            if not g or set(g) & judged:
                continue
            for x in r["rounds"][1:]:
                e = set(g) & set(x["new"])
                if e:
                    same = any(passage[z] == passage[k] for z in e for k in x["seeds"])
                    close = min(abs(z - k) for z in e for k in x["seeds"]) <= near
                    out["a seed's passage" if same else "another passage, near" if close else "farther"] += 1
                    break
    return out


def main_pool_order(a: argparse.Namespace) -> None:
    L = ["# Pool order", ""]
    for d in a.pools:
        P, gap = int(Pool(d / "pool.npz").passage.max()) + 1, gold_gaps(read_rows(d / "gold.jsonl"))
        L.append(
            f"- {d.name}: {P} passages; another gold passage of the question within 10 passages "
            f"{(gap <= 10).mean():.3f}, within 20 {(gap <= 20).mean():.3f} (by chance ~{20 / P:.4f} within 10)"
        )
    for spec in a.found:
        d, h, b = spec.split(":")
        c = found_where(read_loop(Path(h)), read_loop(Path(b)), Pool(Path(d) / "pool.npz").passage)
        n = sum(c.values())
        L.append(
            f"- {Path(d).name}: {n} hops only the head's loop judged: "
            + ", ".join(f"{k} {v} ({v / max(1, n):.0%})" for k, v in c.items())
        )
    write(a.out, "\n".join(L) + "\n")


def write(path: Path | None, text: str) -> None:
    print(text)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def add_head_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--dump", type=Path, required=True, help="run --dump-candidates DIR on the training questions")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--loop", type=Path, help="the dump's loop.jsonl (only for dumps that hold no seeds)")
    ap.add_argument("--C", type=float, default=1e-5)
    ap.add_argument("--out", type=Path)


def add_groups_arguments(ap: argparse.ArgumentParser) -> None:
    add_head_arguments(ap)
    ap.add_argument("--position", choices=LAYOUTS, default="passage")
    ap.add_argument("--draws", type=int, default=10)


def add_models_arguments(ap: argparse.ArgumentParser) -> None:
    add_head_arguments(ap)
    ap.add_argument("--position", choices=LAYOUTS, default="passage")


def add_pool_order_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("pools", type=Path, nargs="+", help="pools/SET folders")
    ap.add_argument("--found", action="append", default=[], metavar="POOLDIR:HEAD_LOOP:BASE_LOOP")
    ap.add_argument("--out", type=Path)
