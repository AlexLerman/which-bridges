"""Trains the judge: a LoRA adapter that turns the 4B's first 16 layers into a decision model, from a teacher's
probabilities (the paper: mammoth-1) on reads of training questions.

A read is one line of a .jsonl: {id, question, events, p, val, chain, ev_gold}, where p[i] is the teacher's probability
that events[i] is needed. The events' tokens come from a pool (--reads FILE POOL.npz), or from the read itself
("tokens": one id list per event; --more-reads FILE). Loss: cross-entropy to p as a soft target + the Brier score.
Of the first file's reads, those marked val are held out and reported at the end, and a tenth of the others validates;
in the other files the reads marked val validate. The checkpoint with the lowest validation Brier score (the mean of the
two groups) is kept.

The paper: 1,805 training reads (855 MuSiQue, 950 of other sources), 3 epochs, on an RTX 4070 SUPER with 12 GB (MLX's
CUDA build). Training on another device or MLX version will not give the same weights bit for bit.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .data import read_rows
from .measures import cut_budget, hops_kept
from .pool import Pool
from .text import stamp, time_left

BRIER = 1.0


def load_reads(path: Path, pool: Pool | None = None) -> list[dict]:
    out = []
    for r in read_rows(path):
        if pool is not None:
            r = {
                **r,
                "tokens": [pool.tokens(e) for e in r["events"]],
                "passage": {e: int(pool.passage[e]) for e in r["events"]},
            }
        if not len(r["events"]) == len(r["p"]) == len(r["tokens"]):
            raise SystemExit(f"{path}: {r['id']}: events, p and tokens differ in length")
        out.append(r)
    return out


def split(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(train, validation, held out): held out = marked val; validation = a fixed tenth of the others (seed 0)."""
    fit = sorted((r for r in rows if not r.get("val")), key=lambda r: r["id"])
    ids = [r["id"] for r in fit]
    random.Random(0).shuffle(ids)
    val = set(ids[: round(0.1 * len(ids))])
    return [r for r in fit if r["id"] not in val], [r for r in fit if r["id"] in val], [r for r in rows if r.get("val")]


def lr_at(step: int, total: int, lr: float, lr_min: float, warmup: float) -> float:
    """Linear warm-up, then a cosine to lr_min (0-based optimizer step)."""
    if total <= 1:
        return lr
    warm = max(1, round(warmup * total)) if warmup > 0 else 0
    if step < warm:
        return lr * (step + 1) / warm
    prog = min(1.0, max(0.0, (step - warm) / max(1, total - warm)))
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))


def soft_loss(logits, p, w):
    """Soft cross-entropy to p plus Brier, weighted by the sampling's importance weights."""
    import mlx.core as mx

    ce = p * mx.logaddexp(0.0, -logits) + (1 - p) * mx.logaddexp(0.0, logits)
    per = ce + BRIER * (mx.sigmoid(logits) - p) ** 2
    return (per * w).sum() / w.sum()


def sample_blocks(p: np.ndarray, n: int, rng: random.Random, hi: float = 0.3) -> tuple[list[int], np.ndarray]:
    """n of a read's events for one step (all of them do not fit 12 GB): up to n / 2 with teacher p >= hi, the rest from
    the others, each weighted by its group's size over its sample size, so the weighted loss estimates the loss over
    every event and p stays calibrated."""
    idx = list(range(len(p)))
    if len(idx) <= n:
        return idx, np.ones(len(idx))
    top, low = [i for i in idx if p[i] >= hi], [i for i in idx if p[i] < hi]
    k_low = min(len(low), n - min(len(top), n // 2))
    k_top = min(len(top), n - k_low)
    pick = rng.sample(top, k_top) + rng.sample(low, k_low)
    w = np.array([len(top) / max(1, k_top)] * k_top + [len(low) / max(1, k_low)] * k_low)
    return pick, w / w.mean()


def predict(dm, encode, r: dict, chunk: int) -> np.ndarray:
    import mlx.core as mx

    lead, sep, q = encode(r["question"])
    p = mx.sigmoid(dm(lead, r["tokens"], sep, q, chunk=chunk, eval_chunks=True))
    mx.eval(p)
    mx.clear_cache()
    return np.array(p, np.float64)


def evaluate(rows: list[dict], preds: dict[str, np.ndarray]) -> dict:
    """The Brier score against the teacher and, where the rows have gold, the share with every hop kept at a budget."""
    t, p = (np.concatenate(x) for x in ([r["p"] for r in rows], [preds[r["id"]] for r in rows]))
    out = {"brier": float(np.mean((p - t) ** 2)), "mean_p": float(p.mean()), "teacher_mean_p": float(t.mean())}
    if all("chain" in r and "passage" in r for r in rows):
        for B in (150, 300, 600):
            out[f"every@{B}"] = float(
                np.mean(
                    [
                        all(
                            hops_kept(
                                r["chain"],
                                r["ev_gold"],
                                cut_budget(
                                    r["events"],
                                    preds[r["id"]],
                                    dict(zip(r["events"], map(len, r["tokens"]))).__getitem__,
                                    B,
                                ),
                                r["passage"],
                            )
                        )
                        for r in rows
                    ]
                )
            )
    return out


def loss_and_grad(dm):
    """(lead, events, sep, question, targets, subset, weights) -> (loss, gradients)."""
    import mlx.nn as nn

    from .recurrence import differentiable

    grad = nn.value_and_grad(
        dm,
        lambda dm, lead, events, sep, q, p, subset, w: soft_loss(
            dm(lead, events, sep, q, subset=subset, checkpoint_prefix=True), p, w
        ),
    )

    def run(*args):
        with differentiable(dm.layers()):  # around the whole call: checkpointed layers run again for the gradient
            return grad(dm, *args)

    return run


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--reads", type=Path, nargs=2, metavar=("READS", "POOL"), required=True)
    ap.add_argument("--more-reads", type=Path, action="append", default=[], help="reads that hold their own tokens")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="a folder: decision.safetensors, decision.json, log.jsonl")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (a smoke)")
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=8, help="events with a loss per step")


def main(a: argparse.Namespace) -> None:
    from .judge import load_judge

    tr, va, held = split(load_reads(a.reads[0], Pool(a.reads[1])))
    more = [r for f in a.more_reads for r in load_reads(f)]
    tr, va2 = tr + [r for r in more if not r.get("val")], [r for r in more if r.get("val")]
    tok, dm = load_judge(a.model)
    train(dm, tok, tr, va, va2, held, a)


def train(dm, tok, tr: list[dict], va: list[dict], va2: list[dict], held: list[dict], a: argparse.Namespace) -> None:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    from .judge import encoder

    encode = encoder(tok)
    a.out.mkdir(parents=True, exist_ok=True)
    weights = a.out / "decision.safetensors"
    opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)
    steps = a.max_steps or a.epochs * len(tr)
    total = math.ceil(steps / a.grad_accum)
    stamp(
        f"{len(tr)} training reads, {len(va)} + {len(va2)} validation, {len(held)} held out; {steps} steps; "
        f"{sum(int(np.prod(v.shape)) for v in dm.trainable().values()) / 1e6:.2f}M weights"
    )

    grad = loss_and_grad(dm)
    rng, log = random.Random(1), (a.out / "log.jsonl").open("a")
    best, best_step, step, opt_step, acc, n_acc, losses, t0 = 1e9, -1, 0, 0, None, 0, [], time.perf_counter()

    def validate() -> float:
        out = [evaluate(rows, {r["id"]: predict(dm, encode, r, a.blocks) for r in rows}) for rows in (va, va2) if rows]
        log.write(json.dumps({"step": step, "validation": out}) + "\n")
        log.flush()
        stamp(f"validation @{step}: " + "; ".join(", ".join(f"{k} {v:.4f}" for k, v in m.items()) for m in out))
        return float(np.mean([m["brier"] for m in out]))

    while step < steps:
        order = list(tr)
        rng.shuffle(order)
        for r in order[: steps - step]:
            lead, sep, q = encode(r["question"])
            p = np.array(r["p"], np.float64)
            sub, w = sample_blocks(p, a.blocks, rng)
            loss, g = grad(lead, r["tokens"], sep, q, mx.array(p[sub]), sub, mx.array(w))
            acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
            n_acc += 1
            mx.eval(acc, loss)
            step += 1
            if n_acc == a.grad_accum or step == steps:
                opt.learning_rate = lr_at(opt_step, total, a.lr, a.lr_min, a.warmup)
                opt.update(dm, tree_map(lambda x, n=n_acc: x / n, acc))
                mx.eval(dm.trainable_parameters(), opt.state)
                acc, n_acc, opt_step = None, 0, opt_step + 1
            del g
            losses.append(float(loss))
            if step % 25 == 0 or step == steps:
                stamp(f"step {time_left(step, steps, t0)} | loss {np.mean(losses[-25:]):.4f}")
            if step % a.eval_every == 0 or step == steps or step % len(tr) == 0:
                v = validate()
                if v < best:
                    best, best_step = v, step
                    dm.save(weights, {"step": step, "trained_on": len(tr)})
                    stamp(f"saved (step {step}, validation Brier {v:.5f})")
            mx.clear_cache()
    if best_step < 0:
        raise SystemExit(
            "no checkpoint: the validation score was never a number (no validation reads, or training diverged)"
        )
    dm.load_weights(list(mx.load(str(weights)).items()))
    if held:
        m = evaluate(held, {r["id"]: predict(dm, encode, r, a.blocks) for r in held})
        t = evaluate(held, {r["id"]: np.array(r["p"]) for r in held})
        log.write(json.dumps({"step": best_step, "held_out": m, "teacher": t}) + "\n")
        stamp(f"held out ({len(held)}): {m}; the teacher: {t}")
    log.close()
