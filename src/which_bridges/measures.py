"""Rankings, cuts and recall measures over a loop's rows, and the paired comparison of two loops.

A row: {id, hops, chain, ev_gold, rounds: [{pool, logits, seeds, new, activated}], bm25 | hybrid: [[event, score]]}.
Arms: E0 = round 0 judged, J1 = after one round, J2 = after two."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .pool import Pool

ARMS = ("E0", "J1", "J2")
KS = (1, 2, 5, 10, 16)
BUDGETS = (100, 150, 200, 300, 400, 500, 600, 800, 1000, 1250, 1500)


def read_loop(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (x for x in Path(path).read_text().splitlines() if x.strip()))}


def arm_view(rounds: list[dict], arm: str) -> tuple[list[int], list[int], np.ndarray]:
    """(ranking of every judged event, the last pool in corpus order, its logits). The last pool ranks first, then the
    earlier pools' other events. A loop that stopped early gives its last round to the later arms."""
    k = min(ARMS.index(arm), len(rounds) - 1)
    ranking, seen = [], set()
    for rd in reversed(rounds[: k + 1]):
        lg = dict(zip(rd["pool"], rd["logits"]))
        for e in sorted(rd["pool"], key=lambda e: (-lg[e], e)):
            if e not in seen:
                seen.add(e)
                ranking.append(e)
    return ranking, rounds[k]["pool"], np.asarray(rounds[k]["logits"], np.float64)


def cut_budget(events: list[int], logits: np.ndarray, length, budget: int) -> list[int]:
    """The top-scored events until their tokens reach `budget` (the last one may cross it)."""
    out, t = [], 0
    for i in np.argsort(-logits, kind="stable"):
        if t >= budget:
            break
        out.append(events[i])
        t += length(events[i])
    return out


def hops_kept(chain: list[int], ev_gold: list, events, passage) -> list[bool]:
    """Per hop: an answer event is among `events` (or, where none was located, any event of the hop's passage)."""
    s = {int(e) for e in events}
    ps = {int(passage[e]) for e in s}
    return [bool(s & set(g)) if g else int(c) in ps for c, g in zip(chain, ev_gold)]


def recall_at(chain: list[int], ranking: list[int], passage, k: int) -> tuple[float, bool]:
    """(share of the supporting passages among the first k distinct passages ranked, all of them)."""
    top = list(dict.fromkeys(int(passage[e]) for e in ranking))[:k]
    g = {int(c) for c in chain}
    got = len(g & set(top))
    return got / max(1, len(g)), got == len(g)


def question_measures(row: dict, pool: Pool) -> dict[str, dict[str, float]]:
    out = {}
    for arm in ARMS:
        ranking, last, lg = arm_view(row["rounds"], arm)
        m = {}
        for k in KS:
            m[f"R@{k}"], m[f"all@{k}"] = recall_at(row["chain"], ranking, pool.passage, k)
        m["judged"] = all(hops_kept(row["chain"], row["ev_gold"], ranking, pool.passage))
        for B in BUDGETS:
            keep = cut_budget(last, lg, pool.length, B)
            m[f"every@{B}"] = all(hops_kept(row["chain"], row["ev_gold"], keep, pool.passage))
            if B in (600, 1500):
                m[f"tokens@{B}"] = sum(pool.length(e) for e in keep)
        out[arm] = {k: float(v) for k, v in m.items()}
    return out


def paired_ci(diff, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the mean of paired differences."""
    d = np.asarray(diff, np.float64)
    if not len(d):
        return float("nan"), float("nan")
    m = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


# --- commands: compare, recall ----------------------------------------------------------------------------------------


COMPARED = ("R@5", "R@10", "all@10", "R@16", "all@16", "judged", "every@600", "every@1500")


def load_measures(path: Path, pool: Path | None) -> tuple[dict[str, dict], dict[str, int]]:
    """Per-question measures of a loop.jsonl (with its pool), or of a results/*.json.gz made by `measure`."""
    if str(path).endswith(".json.gz"):
        import gzip

        d = json.loads(gzip.decompress(Path(path).read_bytes()))
        return {
            q: {arm: dict(zip(d["measures"], v)) for arm, v in arms.items()} for q, arms in d["questions"].items()
        }, d["hops"]
    if pool is None:
        raise SystemExit(f"{path}: a loop.jsonl needs its pool")
    p, rows = Pool(pool), read_loop(path)
    return {q: question_measures(r, p) for q, r in rows.items()}, {q: int(r["hops"]) for q, r in rows.items()}


def save_measures(path: Path, per: dict[str, dict], hops: dict[str, int], note: str = "") -> None:
    import gzip

    names = list(next(iter(per.values()))[ARMS[0]])
    d = {
        "note": note,
        "measures": names,
        "hops": hops,
        "questions": {q: {arm: [m[arm][n] for n in names] for arm in ARMS} for q, m in per.items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(gzip.compress(json.dumps(d, separators=(",", ":")).encode(), mtime=0))


def compare(new: dict, base: dict, hops: dict[str, int], measures=COMPARED) -> tuple[str, dict]:
    ids = [q for q in base if q in new]
    if not ids:
        raise SystemExit("no question in both")
    lines = [
        f"{len(ids)} questions; values in %, differences new - base with 95% paired bootstrap intervals",
        "",
        "| arm | measure | new | base | difference | better / worse |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    out = {}
    for arm in ARMS:
        for k in measures:
            x, y = (100 * np.array([s[q][arm][k] for q in ids]) for s in (new, base))
            lo, hi = paired_ci(x - y)
            out[f"{arm} {k}"] = {
                "new": float(x.mean()),
                "base": float(y.mean()),
                "diff": float((x - y).mean()),
                "lo": lo,
                "hi": hi,
            }
            lines.append(
                f"| {arm} | {k} | {x.mean():.1f} | {y.mean():.1f} | {(x - y).mean():+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                f"{int((x > y).sum())} / {int((x < y).sum())} |"
            )
    lines += ["", "J2 every@600 by hop count (new / base):"]
    for h in sorted({hops[q] for q in ids}):
        ix = [q for q in ids if hops[q] == h]
        a, b = (100 * np.mean([s[q]["J2"]["every@600"] for q in ix]) for s in (new, base))
        lines.append(f"- {h}-hop ({len(ix)}): {a:.1f} / {b:.1f}")
    return "\n".join(lines) + "\n", out


def add_compare_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--new", type=Path, required=True, help="loop.jsonl, or a results/*.json.gz")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--pool", type=Path, help="the pool.npz of a loop.jsonl")
    ap.add_argument("--base-pool", type=Path, help="the base's pool when it differs (events against passages)")
    ap.add_argument("--out", type=Path)


def main_compare(a: argparse.Namespace) -> None:
    new, _ = load_measures(a.new, a.pool)
    base, hops = load_measures(a.base, a.base_pool or a.pool)
    text, d = compare(new, base, hops)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
        a.out.with_suffix(".json").write_text(json.dumps(d, indent=1))


def add_order_arguments(ap: argparse.ArgumentParser) -> None:
    for n, text in (
        ("head", "the head, file order"),
        ("base", "our SAG2 loop, file order"),
        ("shuffled-head", "the head, passages shuffled"),
        ("shuffled-base", "our SAG2 loop, passages shuffled"),
    ):
        ap.add_argument(f"--{n}", type=Path, required=True, help=text + ": loop.jsonl, or a results/*.json.gz")
    ap.add_argument("--pool", type=Path, help="the pool.npz of the loop.jsonl files")


def main_order(a: argparse.Namespace) -> None:
    """Does the head's gain change when the passages are shuffled? Paired by question, after two rounds."""
    runs = {n: load_measures(getattr(a, n), a.pool)[0] for n in ("head", "base", "shuffled_head", "shuffled_base")}
    ids = sorted(runs["shuffled_head"])  # the file-order runs may hold more questions
    if sorted(runs["shuffled_base"]) != ids or any(q not in runs[n] for n in ("head", "base") for q in ids):
        raise SystemExit("the shuffled runs must hold the same questions, and the others every one of them")

    def f(d):
        return "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in (d.mean(), *paired_ci(d))))

    print(
        f"{len(ids)} questions, %, gains with 95% paired bootstrap intervals\n\n"
        "| measure | loop, file order | + head | gain | loop, shuffled | + head | gain | change in the gain |\n"
        "|" + " --- |" * 8
    )
    for k in ("every@600", "all@16", "R@5"):
        x = {n: np.array([r[q]["J2"][k] for q in ids]) for n, r in runs.items()}
        g0, g1 = x["head"] - x["base"], x["shuffled_head"] - x["shuffled_base"]
        v = {n: f"{100 * y.mean():.1f}" for n, y in x.items()}
        print(
            f"| {k} | {v['base']} | {v['head']} | {f(g0)} | "
            f"{v['shuffled_base']} | {v['shuffled_head']} | {f(g1)} | {f(g1 - g0)} |"
        )


def add_share_arguments(ap: argparse.ArgumentParser) -> None:
    for n, text in (("base", "our SAG2 loop"), ("head", "+ the head"), ("fusion", "+ an untrained fusion")):
        ap.add_argument(f"--{n}", type=Path, required=True, help=text + ": loop.jsonl, or a results/*.json.gz")
    ap.add_argument("--pool", type=Path, help="the pool.npz of the loop.jsonl files")


def main_share(a: argparse.Namespace) -> None:
    """The untrained fusion's share of the head's gain, (fusion - base) / (head - base), after two rounds."""
    b, h, f = (load_measures(x, a.pool)[0] for x in (a.base, a.head, a.fusion))
    ids = sorted(f)
    if any(q not in x for x in (b, h) for q in ids):
        raise SystemExit("every question of the fusion needs its rows in the other two runs")
    ix = np.random.default_rng(0).integers(0, len(ids), size=(10_000, len(ids)))

    def ci(v):
        return tuple(np.quantile(v, (0.025, 0.975)))

    def gain(d):
        return "{:+.1f} [{:+.1f}, {:+.1f}]".format(100 * d.mean(), *ci(100 * d[ix].mean(1)))

    print(
        f"{len(ids)} questions, %, 95% paired bootstrap intervals\n\n"
        "| measure | loop | fusion | head | fusion - loop | head - loop | head - fusion | share of the head's gain |\n"
        "|" + " --- |" * 8
    )
    for k in ("every@600", "all@16", "R@5"):
        x, y, z = (np.array([r[q]["J2"][k] for q in ids]) for r in (b, h, f))
        d = (y - x)[ix].mean(1)
        share = (
            ""
            if y.mean() <= x.mean() or (d <= 0).any()
            else "{:.0f}% [{:.0f}, {:.0f}]".format(
                *(100 * v for v in ((z - x).mean() / (y - x).mean(), *ci((z - x)[ix].mean(1) / d)))
            )
        )
        print(
            f"| {k} | {100 * x.mean():.1f} | {100 * z.mean():.1f} | {100 * y.mean():.1f} | "
            f"{gain(z - x)} | {gain(y - x)} | {gain(y - z)} | {share} |"
        )


def add_recall_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("runs", nargs="+", help="NAME=loop.jsonl:pool.npz, or NAME=results/x.json.gz")
    ap.add_argument("--save", type=Path, help="write each run's per-question measures to DIR/NAME.json.gz")


def main_recall(a: argparse.Namespace) -> None:
    cols = ("R@1", "R@2", "R@5", "R@10", "all@10", "all@16", "every@600", "tokens@600")
    print(
        "| run | arm | n | "
        + " | ".join(c.replace("all@10", "AE@10") for c in cols)
        + " |\n| --- | --- | --- |"
        + " --- |" * len(cols)
    )
    for spec in a.runs:
        name, rest = spec.split("=", 1)
        loop, _, pool = rest.partition(":")
        per, hops = load_measures(Path(loop), Path(pool) if pool else None)
        for arm in ARMS:
            v = {c: np.mean([m[arm][c] for m in per.values()]) for c in cols}
            print(
                f"| {name} | {arm} | {len(per)} | "
                + " | ".join(f"{v[c]:.0f}" if c.startswith("tokens") else f"{100 * v[c]:.2f}" for c in cols)
                + " |"
            )
        if a.save:
            save_measures(a.save / f"{name}.json.gz", per, hops)


def add_budget_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("runs", nargs="+", help="NAME=loop.jsonl:pool.npz, or NAME=results/x.json.gz")
    ap.add_argument("--arm", choices=ARMS, default="J2")


def main_budget(a: argparse.Namespace) -> None:
    print("| run | " + " | ".join(map(str, BUDGETS)) + " |\n| --- |" + " --- |" * len(BUDGETS))
    for spec in a.runs:
        name, rest = spec.split("=", 1)
        loop, _, pool = rest.partition(":")
        per, _ = load_measures(Path(loop), Path(pool) if pool else None)
        print(
            f"| {name} | "
            + " | ".join(f"{100 * np.mean([m[a.arm][f'every@{B}'] for m in per.values()]):.1f}" for B in BUDGETS)
            + " |"
        )
