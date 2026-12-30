"""A pool: every event of a corpus with its token ids and passage. Saved as an npz (ids, off, passage)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Pool:
    """Events 0 .. E-1 in corpus order; each passage is one contiguous run of events. `ids[off[e]: off[e + 1]]` are
    event e's token ids and `passage[e]` its passage number."""

    def __init__(self, path: Path | str | dict):
        z = path if isinstance(path, dict) else np.load(path)
        self.ids, self.off, self.passage = (
            np.asarray(z["ids"]),
            np.asarray(z["off"], np.int64),
            np.asarray(z["passage"], np.int64),
        )
        self.E = len(self.passage)
        if len(self.off) != self.E + 1:
            raise ValueError("off must have one entry more than passage")
        self.avglen = float(np.mean(np.diff(self.off))) if self.E else 0.0

    def tokens(self, e: int) -> list[int]:
        return self.ids[self.off[e] : self.off[e + 1]].tolist()

    def length(self, e: int) -> int:
        return int(self.off[e + 1] - self.off[e])

    def neighbours(self, e: int, n: int) -> list[int]:
        """Up to n events on each side of e, from e's own passage."""
        return [x for x in range(e - n, e + n + 1) if x != e and 0 <= x < self.E and self.passage[x] == self.passage[e]]

    def by_passage(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for e, p in enumerate(self.passage.tolist()):
            out.setdefault(p, []).append(e)
        return out


def save_pool(path: Path | str, ids, off, passage) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.asarray(ids, np.int32), off=np.asarray(off, np.int64), passage=np.asarray(passage, np.int64))


def passage_pool(pool: Pool) -> tuple[dict, np.ndarray]:
    """(the pool with whole passages as its units, the unit of each event). A unit's tokens are its events' in order, so
    the loop, the judge, BM25 and the head's features run on it unchanged."""
    p = pool.passage
    if (np.diff(p) < 0).any():
        raise ValueError("passages must be in event order (each passage one contiguous run)")
    first = np.concatenate([[0], np.flatnonzero(np.diff(p)) + 1])
    unit = np.cumsum(np.concatenate([[0], (np.diff(p) > 0).astype(np.int64)]))
    return {
        "ids": pool.ids,
        "off": np.concatenate([pool.off[first], [pool.off[-1]]]),
        "passage": np.arange(len(first)),
    }, unit


def map_gold(row: dict, unit: np.ndarray, unit_of_passage) -> dict:
    """A gold row in passage units. A hop with no located answer event (None) stays None: the measures then count the
    hop's supporting passage, which is the passage-level answer anyway."""
    return {
        **row,
        "ev_gold": [None if hop is None else sorted({int(unit[int(e)]) for e in hop}) for hop in row["ev_gold"]],
        "chain": [int(unit_of_passage(int(c))) for c in row["chain"]],
    }
