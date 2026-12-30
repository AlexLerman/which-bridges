"""The answer reader: Qwen3.5-4B reads the selected events (or the RAG baseline's excerpts) as text and answers.

Greedy, at most 512 tokens, no thinking. With --think N the model first thinks for up to N sampled tokens (then the
block is closed) and the answer stays greedy; --steer adds a fixed vector to the hidden states of two layers while it
thinks, from the 128th thinking token on (the paper's paragraph "A reader that thinks").
`read` writes one row per question to OUT (.jsonl) and resumes from it."""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from .data import file_id, read_rows, resume_rows
from .decision_mode import backbone_of
from .pool import Pool
from .text import normalize_answer, stamp, time_left

SYSTEM = "You are a helpful assistant."
INSTRUCTION = (
    "Here are excerpts from documents you have read, each with its document's title. Answer the question based on "
    "them, concisely.\n\nExcerpts:\n\n"
)
SAMPLING = {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}  # Qwen3.5's settings for general tasks
PRESENCE = 1.5


def excerpts(pool: Pool, passages: list, tok, events: list[int]) -> str:
    """One line per event, in corpus order: [passage title] text."""
    return "\n".join(
        f"[{passages[int(pool.passage[e])][0]}] {tok.decode(pool.tokens(e)).strip()}" for e in sorted(events)
    )


def prompt(tok, context: str, question: str, in_system: bool, thinking: bool = False) -> str:
    """in_system: the excerpts in the system message and the question alone from the user (our selections); else both in
    the user message (the RAG baseline, as it was run)."""
    if in_system:
        system, user = f"{SYSTEM}\n\n{INSTRUCTION}{context}", question
    else:
        system, user = SYSTEM, f"{INSTRUCTION}{context}\n\nQuestion: {question}"
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def string_match(prediction: str, golds: list[str]) -> bool:
    """Whether a gold answer is in the prediction, both normalized; a gold with nothing left ("The") matches nothing."""
    said = normalize_answer(prediction)
    return any(g in said for g in map(normalize_answer, golds) if g)


class Steering:
    """Adds alpha * scale_l * vec_l to the output of each layer l of the npz while `on`."""

    def __init__(self, path: Path, backbone, alpha: float):
        z = np.load(path, allow_pickle=False)
        self.on = False
        for i in z["layers"].tolist():
            layer, base = backbone.layers[int(i)], type(backbone.layers[int(i)])
            add = mx.array((alpha * float(z[f"scale_l{i}"][0]) * z[f"vec_l{i}"]).reshape(1, 1, -1), dtype=mx.float32)

            def call(this, *args, _base=base, _add=add, **kw):
                h = _base.__call__(this, *args, **kw)
                return h + _add.astype(h.dtype) if self.on else h

            layer.__class__ = type(f"Steered{base.__name__}", (base,), {"__call__": call})


class Reader:
    def __init__(
        self,
        model,
        tok,
        max_tokens: int = 512,
        think: int = 0,
        steer: Path | None = None,
        alpha: float = 0.3,
        steer_from: int = 128,
    ):
        self.model, self.tok, self.max_tokens, self.think, self.steer_from = model, tok, max_tokens, think, steer_from
        self.backbone = backbone_of(model)
        lm = getattr(model, "language_model", model)
        self.head = self.backbone.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
        self.steering = Steering(steer, self.backbone, alpha) if steer else None
        self.eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])

    def _picker(self, history: list[int]):
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        sampler = make_sampler(**SAMPLING)
        procs = make_logits_processors(presence_penalty=PRESENCE, presence_context_size=max(1, self.think))

        def pick(row) -> int:
            logits = row.reshape(1, -1).astype(mx.float32)
            for proc in procs if history else ():
                logits = proc(mx.array(history), logits)
            return int(sampler(logits - mx.logsumexp(logits, axis=-1, keepdims=True)).item())

        return pick

    def answer(self, context: str, question: str, in_system: bool) -> dict:
        from mlx_lm.models.cache import make_prompt_cache

        shared = self.tok.encode(prompt(self.tok, context, question, in_system))[
            :-8
        ]  # read in chunks, then the rest at once
        text = prompt(self.tok, context, question, in_system, thinking=bool(self.think))
        ids = self.tok.encode(text)
        if ids[: len(shared)] != shared:
            raise ValueError("the thinking prompt does not continue the plain one")
        cache = make_prompt_cache(self.model)
        for i in range(0, len(shared), 512):
            self.backbone(mx.array(shared[i : i + 512])[None], cache=cache)
            mx.eval([c.state for c in cache])

        def choose(row):
            return row.argmax().item()

        def step(tokens: list[int]) -> int:
            return choose(self.head(self.backbone(mx.array(tokens)[None], cache=cache))[0, -1])

        out: dict = {}
        if self.think:
            mx.random.seed(zlib.crc32(text.encode("utf-8")) % (2**31))
            thinking: list[int] = []
            tok = step(
                ids[len(shared) :]
            )  # the block's first token is greedy, the rest are sampled (as in the paper's runs)
            choose = self._picker(thinking)

            def choose_answer(row):
                return row.argmax().item()

            (end,) = self.tok.encode("</think>", add_special_tokens=False)
            while len(thinking) < self.think and tok not in self.eos and tok != end:
                thinking.append(tok)
                if self.steering:
                    self.steering.on = len(thinking) >= self.steer_from
                tok = step([tok])
                if self.steering:
                    self.steering.on = False
            choose = choose_answer
            tok = step([end]) if tok == end else step(self.tok.encode("\n</think>\n\n", add_special_tokens=False))
            out.update(
                thinking=self.tok.decode(thinking).strip(),
                thinking_tokens=len(thinking),
                cut_off=len(thinking) >= self.think,
            )
        else:
            tok = step(ids[len(shared) :])
        answer: list[int] = []
        while len(answer) < self.max_tokens and tok not in self.eos:
            answer.append(tok)
            tok = step([tok])
        mx.clear_cache()
        return {"prediction": self.tok.decode(answer).strip(), "prompt_tokens": len(ids), **out}


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pool-dir", type=Path, required=True, help="pools/SET (pool.npz, passages.json, gold.jsonl)")
    ap.add_argument("--selection", type=Path, help="{question id: [events]}, from `select`")
    ap.add_argument("--excerpts", type=Path, help="{question id: text}, from `rag`")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="answers (.jsonl)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--steer", type=Path, help="assets/steering.npz")
    ap.add_argument("--steer-alpha", type=float, default=0.3)
    ap.add_argument("--only-ids", type=Path)


def main(a: argparse.Namespace) -> None:
    if bool(a.selection) == bool(a.excerpts):
        raise SystemExit("give --selection or --excerpts")
    import mlx_lm

    from . import recurrence

    recurrence.install()
    given = json.loads((a.selection or a.excerpts).read_text(encoding="utf-8"))
    want = set(json.loads(a.only_ids.read_text())) if a.only_ids else set(given)
    qs = [q for q in read_rows(a.pool_dir / "gold.jsonl") if q["id"] in want]
    if len(qs) != len(want):
        raise SystemExit(f"{len(want) - len(qs)} questions are not in {a.pool_dir}/gold.jsonl")
    rows = resume_rows(
        a.out,
        {
            "read": file_id(a.selection or a.excerpts),
            "model": a.model.name,
            "max_tokens": a.max_tokens,
            "think": a.think,
            "steer": file_id(a.steer) if a.steer else None,
            "steer_alpha": a.steer_alpha,
        },
    )
    todo = [q for q in qs if q["id"] not in {r["id"] for r in rows}]
    stamp(f"{len(qs)} questions ({len(rows)} done)")
    if todo:
        mx.set_cache_limit(2 * 2**30)
        model, tok = mlx_lm.load(str(a.model))
        reader = Reader(model, tok, a.max_tokens, a.think, a.steer, a.steer_alpha)
        pool = Pool(a.pool_dir / "pool.npz")
        passages = json.loads((a.pool_dir / "passages.json").read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        with open(a.out, "a", encoding="utf-8") as f:
            for n, q in enumerate(todo, 1):
                context = given[q["id"]] if a.excerpts else excerpts(pool, passages, tok, given[q["id"]])
                r = {"id": q["id"], **reader.answer(context, q["question"], in_system=not a.excerpts)}
                r["match"] = string_match(r["prediction"], [q["answer"], *q["aliases"]])
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if n <= 3 or n % 10 == 0 or n == len(todo):
                    stamp(time_left(n, len(todo), t0))
    stamp(f"{a.out}: string match {100 * np.mean([r['match'] for r in rows]):.1f}% of {len(rows)}")
