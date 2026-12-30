"""The local judge: which events of a pool does the question need? (decision_mode.py on Qwen3.5-4B's first 16
layers.)"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from . import recurrence
from .decision_mode import DecisionConfig, DecisionMode, backbone_of
from .pool import Pool

LEAD, SEP = "Document excerpts:\n", "\n"


def load_judge(model_dir: Path, adapter: Path | None = None, config: DecisionConfig | None = None, loaded=None):
    """(tokenizer, DecisionMode). The model's layers above the judge's depth are dropped. Without an adapter file, a
    fresh adapter to train (seed 0). loaded: (model, tokenizer) already in memory (tests)."""
    recurrence.install()
    if loaded is None:
        import mlx_lm

        model, tok = mlx_lm.load(str(model_dir))
    else:
        model, tok = loaded
    bb = backbone_of(model)
    if adapter is not None:
        depth = DecisionMode.read_config(adapter).depth
    else:
        config = config or DecisionConfig()
        depth = config.depth
    if depth < len(bb.layers):
        bb.layers = bb.layers[:depth]
        mx.clear_cache()
    if adapter is not None:
        return tok, DecisionMode.load(bb, adapter)
    mx.random.seed(0)
    return tok, DecisionMode(bb, config).attach()


def encoder(tok):
    """question text -> (lead, separator, question) token ids."""

    def enc(s):
        return [int(t) for t in tok.encode(s, add_special_tokens=False)]

    lead, sep = enc(LEAD), enc(SEP)
    return lambda question: (lead, sep, enc("\nQuestion: " + question))


class Judge:
    """for_question(q)(events in corpus order) -> each event's logit."""

    def __init__(self, model_dir: Path, adapter: Path, pool: Pool, chunk: int = 16, cache_gb: float = 2.0, loaded=None):
        mx.set_cache_limit(
            int(cache_gb * 2**30)
        )  # freed buffers past this go back to the system; results do not change
        tok, self.dm = load_judge(model_dir, adapter, loaded=loaded)
        self.dm.prepare_inference()
        self.encode, self.pool, self.chunk = encoder(tok), pool, chunk

    def for_question(self, q: dict):
        lead, sep, question = self.encode(q["question"])

        def judge(events: list[int]) -> np.ndarray:
            lg = self.dm(lead, [self.pool.tokens(e) for e in events], sep, question, chunk=self.chunk, eval_chunks=True)
            mx.eval(lg)
            out = np.array(lg, dtype=np.float64)
            mx.clear_cache()
            return out

        return judge
