"""What the reader gets from a finished loop: `select` cuts each question's ranking to the events to read.

k5     the first 5 events of the ranking
p5     the first 5 passages of the ranking, read whole (events or passages as the loop's units)
b600   the last pool's top events until their tokens reach 600
bsel   the last pool's events in score order, each added only while the total stays within the question's budget, taken
       from another selection (--budget-from): the same tokens as five whole passages, never over
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .measures import ARMS, arm_view, cut_budget, read_loop
from .pool import Pool
from .text import stamp

RULES = ("k5", "p5", "b600", "bsel")


def cut(
    rule: str, rounds: list[dict], arm: str, units: Pool, events_of: dict[int, list[int]], budget: int | None = None
) -> list[int]:
    """The kept events (of the event pool, in corpus order). units: the loop's pool; events_of: passage -> its
    events."""
    ranking, last, lg = arm_view(rounds, arm)
    if rule == "p5":
        ps = list(dict.fromkeys(int(units.passage[u]) for u in ranking))[:5]
        return sorted(e for p in ps for e in events_of[p])
    if rule == "k5":
        return sorted(ranking[:5])
    if rule == "b600":
        return sorted(cut_budget(last, lg, units.length, 600))
    if rule == "bsel":
        if budget is None:
            raise ValueError("bsel needs a budget")
        out, t = [], 0
        for i in np.argsort(-lg, kind="stable"):
            if t + units.length(last[i]) <= budget:
                out.append(last[i])
                t += units.length(last[i])
        return sorted(out)
    raise ValueError(rule)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--loop", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True, help="the event pool.npz (what is read)")
    ap.add_argument("--unit-pool", type=Path, help="pool_passages.npz for a loop over whole passages (rule p5)")
    ap.add_argument("--rule", choices=RULES, required=True)
    ap.add_argument("--arm", choices=ARMS, default="J2")
    ap.add_argument("--budget-from", type=Path, help="bsel: the selection whose tokens are each question's budget")
    ap.add_argument("--only-ids", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="{question id: [events]} (.json)")


def main(a: argparse.Namespace) -> None:
    pool = Pool(a.pool)
    units, events_of = Pool(a.unit_pool) if a.unit_pool else pool, pool.by_passage()
    if a.unit_pool:
        if a.rule != "p5":
            raise SystemExit("--unit-pool: only rule p5 is defined for a loop over passages")
        if any(
            units.length(u) != sum(pool.length(e) for e in events_of[p]) for u, p in enumerate(units.passage.tolist())
        ):
            raise SystemExit(f"{a.unit_pool} is not {a.pool}'s passages")
    if (a.rule == "bsel") != bool(a.budget_from):
        raise SystemExit("rule bsel and --budget-from go together")
    budget = (
        {q: sum(pool.length(e) for e in v) for q, v in json.loads(a.budget_from.read_text()).items()}
        if a.budget_from
        else {}
    )
    rows = read_loop(a.loop)
    if a.only_ids:
        rows = {q: rows[q] for q in json.loads(a.only_ids.read_text())}
    out = {q: cut(a.rule, r["rounds"], a.arm, units, events_of, budget.get(q)) for q, r in rows.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    stamp(
        f"{a.out}: {a.rule} of {a.arm}, {len(out)} questions, {np.mean([len(v) for v in out.values()]):.1f} events and "
        f"{np.mean([sum(pool.length(e) for e in v) for v in out.values()]):.0f} tokens a question"
    )
