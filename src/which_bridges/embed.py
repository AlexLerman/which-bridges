"""Qwen3-Embedding-0.6B (the head's embedder features, hybrid round 0, the RAG baseline) and Qwen3-Reranker-0.6B (the
RAG baseline), in MLX."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

QUERY_INSTRUCTION = "Instruct: Given a question about a conversation, retrieve the passage that answers it\nQuery:"


class Embedder:
    """Qwen3-Embedding in MLX. The checkpoint is a bare Qwen3Model (no "model." prefix), so it loads by hand."""

    def __init__(self, model_dir: Path | str, batch: int = 32):
        from mlx_lm.models import qwen3
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text())
        self.model = qwen3.Model(qwen3.ModelArgs.from_dict(config))
        weights = mx.load(str(model_dir / "model.safetensors"))
        self.model.load_weights([(f"model.{k}", v) for k, v in weights.items()], strict=False)
        mx.eval(self.model.parameters())
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.batch = batch

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        """Last-token embeddings, normalized. Texts run in batches of similar length, right-padded: attention is
        causal, so each text's last real token never sees the padding after it. query=True: with the question
        instruction, in Qwen3-Embedding's format."""
        prefix = QUERY_INSTRUCTION if query else ""
        seqs = [self.tokenizer.encode(prefix + t + "<|endoftext|>", add_special_tokens=False) for t in texts]
        out = np.zeros((len(seqs), 0), dtype=np.float32)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for b in range(0, len(order), self.batch):
            idx = order[b : b + self.batch]
            width = max(len(seqs[i]) for i in idx)
            hidden = self.model.model(mx.array([seqs[i] + [0] * (width - len(seqs[i])) for i in idx]))
            vecs = np.array(mx.stack([hidden[k, len(seqs[i]) - 1] for k, i in enumerate(idx)]).astype(mx.float32))
            if out.shape[1] == 0:
                out = np.zeros((len(seqs), vecs.shape[1]), dtype=np.float32)
            out[idx] = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        mx.clear_cache()
        return out


class Reranker:
    """Qwen3-Reranker in MLX: P("yes") that a passage meets the query, from the yes/no logits after its template.
    Passages are scored in right-padded batches (causal attention never reads the padding)."""

    PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
        'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTRUCTION = "Given a question about a conversation, retrieve the passage that answers it"

    def __init__(self, model_dir: Path | str, batch: int = 16):
        from mlx_lm.models import qwen3
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text())
        self.model = qwen3.Model(qwen3.ModelArgs.from_dict(config))
        weights = {k: v for f in sorted(model_dir.glob("model*.safetensors")) for k, v in mx.load(str(f)).items()}
        if config.get("tie_word_embeddings"):
            weights.pop("lm_head.weight", None)
        self.model.load_weights(list(weights.items()))  # strict: a bad load fails loudly
        mx.eval(self.model.parameters())
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.yes, self.no = self.tokenizer.convert_tokens_to_ids("yes"), self.tokenizer.convert_tokens_to_ids("no")
        self.batch = batch

    def scores(self, query: str, passages: list[str]) -> np.ndarray:
        seqs = [
            self.tokenizer.encode(
                f"{self.PREFIX}<Instruct>: {self.INSTRUCTION}\n<Query>: {query}\n<Document>: {p}{self.SUFFIX}",
                add_special_tokens=False,
            )
            for p in passages
        ]
        out = []
        for b in range(0, len(seqs), self.batch):
            part = seqs[b : b + self.batch]
            width = max(len(x) for x in part)
            # the vocabulary head on each passage's last position only
            h = self.model.model(mx.array([x + [0] * (width - len(x)) for x in part]))
            h = mx.stack([h[i, len(x) - 1] for i, x in enumerate(part)])
            last = (
                self.model.model.embed_tokens.as_linear(h)
                if self.model.args.tie_word_embeddings
                else self.model.lm_head(h)
            )
            yes_no = mx.stack([last[:, self.yes], last[:, self.no]], axis=-1).astype(mx.float32)
            out.append(np.array(mx.softmax(yes_no, axis=-1)[:, 0]))
        mx.clear_cache()
        return np.concatenate(out) if out else np.zeros(0)
