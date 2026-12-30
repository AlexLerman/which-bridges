"""The judge: Qwen3.5-4B as a decision model over a pool of events, through a LoRA adapter ("decision mode").

One pass per pool:
  - prefix: lead + the events in corpus order (each followed by a separator) + the question, read once and cached per
    layer (keys / values on the full-attention layers, conv and recurrent state on the Gated DeltaNet layers);
  - blocks: for each event, n learned query vectors followed by the event's own tokens, all blocks in one batch, each
    continuing from its own copy of the prefix cache, so a block sees every event and the question but no other block;
  - readout: RMSNorm + linear on each block's last state at the top adapted layer -> the logit of p(needed).
The pass runs the first `depth` layers only (16 of 32).

The adapter (LoRA on the attention, Gated DeltaNet and MLP projections of layers first_adapted..depth) acts only inside
a pass (DecisionMode.on()); with it off, the wrapped projections return exactly the base projection.

bidirectional (the paper's judge): on the full-attention layers, every token of the event region also sees the later
events' tokens (the Gated DeltaNet layers stay causal: a recurrence has no backward view). The question stays causal.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

FORMAT = "decision-mode-v1"


@dataclass
class DecisionConfig:
    depth: int = 16  # layers run (1-based count: 16 = layers 1-16)
    first_adapted: int = 4  # LoRA on layers first_adapted..depth (1-based)
    rank: int = 16
    alpha: float = 16.0
    n_queries: int = 4
    bidirectional: bool = True  # the event region bidirectional on the full-attention layers
    prefix_adapter: bool = (
        True  # the prefix through the adapter (and trained through), else the base weights, no gradient
    )
    targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


class _Switch:
    """Whether the decision adapter applies (a plain object: not a module, holds no parameters)."""

    def __init__(self):
        self.on = False


class DecisionLoRA(nn.Module):
    """base(x) + scale * (x A) B while the switch is on; exactly base(x) while it is off. B starts at zero."""

    def __init__(self, base: nn.Module, rank: int, alpha: float, switch: _Switch):
        super().__init__()
        out_dim, in_dim = _dims(base)
        self._base = _Hold(base)
        self._switch = switch
        self._inf = _Hold(None)  # optional (dtype, lora_a_cast, (lora_b * scale)_cast) for inference
        self.scale = alpha / rank
        self.lora_a = mx.random.normal((in_dim, rank)) * (1.0 / math.sqrt(in_dim))
        self.lora_b = mx.zeros((rank, out_dim))

    @property
    def base(self) -> nn.Module:
        return self._base.m

    def prepare_inference(self, dtype: mx.Dtype | None = None) -> None:
        dt = dtype or self.lora_a.dtype
        a = self.lora_a.astype(dt)
        bs = (self.lora_b * self.scale).astype(dt)
        mx.eval(a, bs)
        self._inf.m = (dt, a, bs)

    def clear_inference(self) -> None:
        self._inf.m = None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if not self._switch.on:
            return y
        inf = self._inf.m
        if inf is not None and inf[0] == x.dtype:
            return y + ((x @ inf[1]) @ inf[2])
        return y + ((x @ self.lora_a.astype(x.dtype)) @ self.lora_b.astype(x.dtype)) * self.scale


class _Hold:
    """Keeps a module out of the parent's parameter tree (the base projection stays frozen and unsaved)."""

    def __init__(self, m):
        self.m = m


def _dims(mod: nn.Module) -> tuple[int, int]:
    if hasattr(mod, "scales"):  # QuantizedLinear: weight [out, in * bits / 32]
        return int(mod.weight.shape[0]), int(mod.scales.shape[1] * mod.group_size)
    return int(mod.weight.shape[0]), int(mod.weight.shape[1])


class _KV:
    """A full-attention layer's cache for the decision pass: keys / values concatenated (differentiable)."""

    def __init__(self, keys: mx.array | None = None, values: mx.array | None = None):
        self.keys, self.values = keys, values
        self.offset = 0 if keys is None else int(keys.shape[2])

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        if self.keys is None:
            self.keys, self.values = keys, values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        self.offset += int(keys.shape[2])
        return self.keys, self.values

    def tiled(self, n: int) -> _KV:
        if n == 1:
            return _KV(self.keys, self.values)
        return _KV(mx.repeat(self.keys, n, axis=0), mx.repeat(self.values, n, axis=0))

    def frozen(self) -> _KV:
        return _KV(mx.stop_gradient(self.keys), mx.stop_gradient(self.values))


class _State:
    """A Gated DeltaNet layer's cache for the decision pass: [conv state, recurrent state]."""

    lengths = None

    def __init__(self, conv: mx.array | None = None, state: mx.array | None = None):
        self.cache = [conv, state]

    def __getitem__(self, i):
        return self.cache[i]

    def __setitem__(self, i, v):
        self.cache[i] = v

    def advance(self, n: int) -> None:
        pass

    def tiled(self, n: int) -> _State:
        if n == 1:
            return _State(*self.cache)
        return _State(*(None if c is None else mx.repeat(c, n, axis=0) for c in self.cache))

    def frozen(self) -> _State:
        return _State(*(None if c is None else mx.stop_gradient(c) for c in self.cache))


def backbone_of(model: Any) -> Any:
    """The text backbone (embed_tokens, layers) of an mlx-lm model."""
    if hasattr(model, "layers") and hasattr(model, "embed_tokens"):
        return model
    bb = getattr(getattr(model, "language_model", model), "model", None)
    if bb is None or not hasattr(bb, "embed_tokens"):
        raise ValueError("no text backbone found")
    return bb


def _supports_shared_prefix(layer: Any) -> bool:
    attn = getattr(layer, "self_attn", None)
    if attn is None or not all(hasattr(layer, a) for a in ("input_layernorm", "post_attention_layernorm", "mlp")):
        return False
    if not all(
        hasattr(attn, a)
        for a in (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "q_norm",
            "k_norm",
            "rope",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "scale",
        )
    ):
        return False
    qp = attn.q_proj.base if isinstance(attn.q_proj, DecisionLoRA) else attn.q_proj
    return _dims(qp)[0] == int(attn.num_attention_heads) * int(attn.head_dim) * 2


def _shared_prefix_mask(n: int, L: int, T: int) -> mx.array:
    """Boolean attention mask [n * L, T + n * L]: every block token sees the full T-token prefix and causally only its
    own block's tokens (mathematically identical to tiling prefix KV n times with a causal mask)."""
    idx = mx.arange(n * L)
    blk, pos = idx // L, idx % L
    self_mask = (blk[:, None] == blk[None, :]) & (pos[None, :] <= pos[:, None])
    return mx.concatenate([mx.ones((n * L, T), dtype=mx.bool_), self_mask], axis=1)


def _shared_prefix_fa_layer(layer: Any, x: mx.array, kv: _KV, fa_mask: mx.array) -> mx.array:
    """Runs a Qwen3.5 full-attention DecoderLayer over n independent blocks [n, L, D] sharing one prefix _KV [1, Hkv, T,
    head_dim] without tiling or copying the prefix keys / values."""
    attn = layer.self_attn
    n, L, _ = x.shape
    hq, hkv, hd = int(attn.num_attention_heads), int(attn.num_key_value_heads), int(attn.head_dim)
    xn = layer.input_layernorm(x)
    q_proj_out = attn.q_proj(xn)
    queries, gate = mx.split(q_proj_out.reshape(n, L, hq, 2 * hd), 2, axis=-1)
    gate = gate.reshape(n, L, hq * hd)
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    keys = attn.k_norm(attn.k_proj(xn).reshape(n, L, hkv, hd)).transpose(0, 2, 1, 3)
    values = attn.v_proj(xn).reshape(n, L, hkv, hd).transpose(0, 2, 1, 3)
    queries = attn.rope(queries, offset=kv.offset)
    keys = attn.rope(keys, offset=kv.offset)
    q_pack = queries.transpose(1, 0, 2, 3).reshape(1, hq, n * L, hd)
    k_all = mx.concatenate([kv.keys, keys.transpose(1, 0, 2, 3).reshape(1, hkv, n * L, hd)], axis=2)
    v_all = mx.concatenate([kv.values, values.transpose(1, 0, 2, 3).reshape(1, hkv, n * L, hd)], axis=2)
    out = mx.fast.scaled_dot_product_attention(q_pack, k_all, v_all, scale=attn.scale, mask=fa_mask)
    out = out.reshape(hq, n, L, hd).transpose(1, 2, 0, 3).reshape(n, L, hq * hd)
    h = x + attn.o_proj(out * mx.sigmoid(gate))
    return h + layer.mlp(layer.post_attention_layernorm(h))


# A long prefix with an explicit [T, T] mask (the bidirectional event region) runs its full-attention layers
# PREFIX_Q_BLOCK query rows at a time. The fused attention builds the whole score matrix for an array mask, heads x T x
# T floats: > 12 GB at T ~ 14k, which whole-passage pools reach. Each row's softmax still runs over every key, so the
# result is the same; prefixes up to PREFIX_SPLIT_MIN tokens (events: ~3k) run the layer as it is.
PREFIX_Q_BLOCK = 256
PREFIX_SPLIT_MIN = 4096


def _split_prefix(layer: Any, fa_mask: Any, T: int) -> bool:
    return (
        not layer.is_linear
        and isinstance(fa_mask, mx.array)
        and T > PREFIX_SPLIT_MIN
        and _supports_shared_prefix(layer)
    )


def _prefix_fa_layer_split(
    layer: Any, x: mx.array, kv: _KV, fa_mask: mx.array, block: int = 0, eval_blocks: bool = False
) -> mx.array:
    """A Qwen3.5 full-attention DecoderLayer over a prefix [1, T, D] with a [T, T] boolean mask, as layer(x, fa_mask,
    kv) (fills kv the same way) but with the attention taken `block` query rows at a time: score matrix heads x block x
    T instead of heads x T x T."""
    attn = layer.self_attn
    B, T, _ = x.shape
    block = block or PREFIX_Q_BLOCK
    hq, hkv, hd = int(attn.num_attention_heads), int(attn.num_key_value_heads), int(attn.head_dim)
    xn = layer.input_layernorm(x)
    queries, gate = mx.split(attn.q_proj(xn).reshape(B, T, hq, 2 * hd), 2, axis=-1)
    gate = gate.reshape(B, T, hq * hd)
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    keys = attn.k_norm(attn.k_proj(xn).reshape(B, T, hkv, hd)).transpose(0, 2, 1, 3)
    values = attn.v_proj(xn).reshape(B, T, hkv, hd).transpose(0, 2, 1, 3)
    queries = attn.rope(queries, offset=kv.offset)
    keys = attn.rope(keys, offset=kv.offset)
    keys, values = kv.update_and_fetch(keys, values)
    if eval_blocks:  # inference (eval_layers): the shared inputs once, then one block's scores alive at a time
        mx.eval(queries, keys, values, gate)
    outs = []
    for i in range(0, T, block):
        o = mx.fast.scaled_dot_product_attention(
            queries[:, :, i : i + block], keys, values, scale=attn.scale, mask=fa_mask[i : i + block]
        )
        if eval_blocks:
            mx.eval(o)
        outs.append(o)
    out = mx.concatenate(outs, axis=2)
    out = out.transpose(0, 2, 1, 3).reshape(B, T, hq * hd)
    h = x + attn.o_proj(out * mx.sigmoid(gate))
    return h + layer.mlp(layer.post_attention_layernorm(h))


def _prefix_layer(layer: Any, h: mx.array, fa_mask: Any, c: Any, settle: bool = False) -> mx.array:
    """One prefix layer: layer(h, mask, cache), or the split attention for a long prefix with an array mask (settle:
    each block evaluated as it is made; inference only)."""
    if _split_prefix(layer, fa_mask, int(h.shape[1])):
        return _prefix_fa_layer_split(layer, h, c, fa_mask, eval_blocks=settle)
    return layer(h, mask=None if layer.is_linear else fa_mask, cache=c)


def _settle(h: mx.array, c: Any) -> None:
    """Inference prefix (eval_layers): materializes one layer's output and cache before the next layer is built, so only
    one layer's temporaries are alive, and gives a DeltaNet cache's conv state its own buffer (as a view it would keep
    the layer's whole input alive). Values are unchanged."""
    if isinstance(c, _State) and c.cache[0] is not None:
        c.cache[0] = c.cache[0] * 1  # a new buffer of 3 rows (a view is never donated)
    arrs = [h]
    if isinstance(c, _KV):
        arrs += [a for a in (c.keys, c.values) if a is not None]
    elif isinstance(c, _State):
        arrs += [a for a in c.cache if a is not None]
    mx.eval(*arrs)


def _eval_caches(caches: list) -> None:
    arrs = []
    for c in caches:
        if isinstance(c, _KV):
            if c.keys is not None:
                arrs.append(c.keys)
            if c.values is not None:
                arrs.append(c.values)
        elif isinstance(c, _State):
            arrs.extend(a for a in c.cache if a is not None)
    if arrs:
        mx.eval(*arrs)


class DecisionMode(nn.Module):
    """The decision adapter, query vectors and readout for one backbone; attach() wraps the backbone's projections."""

    def __init__(self, backbone: Any, config: DecisionConfig | None = None):
        super().__init__()
        cfg = config or DecisionConfig()
        self._cfg = cfg
        self._bb = _Hold(backbone)
        self._switch = _Switch()
        self._orig = _Hold([])  # (parent, name, base projection): outside the parameter tree
        self._inf_q = _Hold(None)  # optional (dtype, queries_cast) for inference
        # the hidden size and scale from real embeddings: a quantized table's packed weight is narrower (4-bit: d / 8)
        sample = backbone.embed_tokens(mx.arange(min(4096, int(backbone.embed_tokens.weight.shape[0]))))
        d = int(sample.shape[-1])
        emb_std = float(mx.std(sample.astype(mx.float32)).item())
        self.queries = mx.random.normal((cfg.n_queries, d)) * emb_std
        self.norm = nn.RMSNorm(d)
        self.readout = nn.Linear(d, 1)
        self.readout.weight = mx.zeros_like(self.readout.weight)
        self.readout.bias = mx.array([-2.0])  # p ~ 0.12, near the teacher's mean
        self.loras: list[DecisionLoRA] = []
        self._layer_loras = _Hold([])  # per-layer lists of DecisionLoRA (for gradient checkpointing)

    def prepare_inference(self, dtype: mx.Dtype | None = None) -> DecisionMode:
        """Pre-casts LoRA weights (with scale folded into B) and query vectors to the backbone's activation dtype.
        Leaves trainable parameters untouched so save() and training stay unaffected."""
        dt = dtype or self.backbone.embed_tokens(mx.array([0])).dtype
        for lo in self.loras:
            lo.prepare_inference(dt)
        q = self.queries.astype(dt)
        mx.eval(q)
        self._inf_q.m = (dt, q)
        return self

    def clear_inference(self) -> None:
        for lo in self.loras:
            lo.clear_inference()
        self._inf_q.m = None

    @property
    def config(self) -> DecisionConfig:
        return self._cfg

    @property
    def backbone(self) -> Any:
        return self._bb.m

    def layers(self) -> list:
        return list(self.backbone.layers)[: self._cfg.depth]

    # --- adapter ---------------------------------------------------------------------------------------------------

    def attach(self) -> DecisionMode:
        if self._orig.m:
            return self
        cfg = self._cfg
        loras = []
        layer_loras: list[list[DecisionLoRA]] = []
        for i, layer in enumerate(self.layers()):
            cur: list[DecisionLoRA] = []
            if i + 1 >= cfg.first_adapted:
                for parent in (getattr(layer, "self_attn", None), getattr(layer, "linear_attn", None), layer.mlp):
                    if parent is None:
                        continue
                    for name in cfg.targets:
                        mod = getattr(parent, name, None)
                        if mod is None or isinstance(mod, DecisionLoRA) or not hasattr(mod, "weight"):
                            continue
                        lo = DecisionLoRA(mod, cfg.rank, cfg.alpha, self._switch)
                        setattr(parent, name, lo)
                        self._orig.m.append((parent, name, mod))
                        loras.append(lo)
                        cur.append(lo)
            layer_loras.append(cur)
        self.loras = loras
        self._layer_loras.m = layer_loras
        return self

    def detach(self) -> None:
        for parent, name, mod in reversed(self._orig.m):
            setattr(parent, name, mod)
        self._orig.m = []
        self._layer_loras.m = []

    class _On:
        def __init__(self, sw: _Switch):
            self.sw = sw

        def __enter__(self):
            self.prev, self.sw.on = self.sw.on, True

        def __exit__(self, *exc):
            self.sw.on = self.prev

    def on(self) -> _On:
        return DecisionMode._On(self._switch)

    # --- the pass --------------------------------------------------------------------------------------------------

    def _checkpoint_prefix_layer(
        self, layer: Any, loras: list[DecisionLoRA], h: mx.array, fa_mask: Any
    ) -> tuple[mx.array, Any]:
        """Runs one prefix layer under mx.checkpoint with all layer LoRA weights passed as explicit positional inputs
        so MLX propagates exact gradients into lora_a/lora_b while freeing intermediate activations during forward."""
        flat = [p for lo in loras for p in (lo.lora_a, lo.lora_b)]

        def _step(h_in: mx.array, *ab: mx.array):
            saved = [(lo.lora_a, lo.lora_b) for lo in loras]
            for j, lo in enumerate(loras):
                lo.lora_a = ab[2 * j]
                lo.lora_b = ab[2 * j + 1]
            try:
                c = _State() if layer.is_linear else _KV()
                with self.on():
                    h_out = layer(h_in, mask=None if layer.is_linear else fa_mask, cache=c)
                if layer.is_linear:
                    return h_out, c.cache[0], c.cache[1]
                return h_out, c.keys, c.values
            finally:
                for lo, (sa, sb) in zip(loras, saved):
                    lo.lora_a, lo.lora_b = sa, sb

        h_out, c0, c1 = mx.checkpoint(_step)(h, *flat)
        return h_out, (_State(c0, c1) if layer.is_linear else _KV(c0, c1))

    def _checkpoint_block_layer(self, layer: Any, loras: list[DecisionLoRA], x: mx.array, c: Any, n: int) -> mx.array:
        """Runs one block layer under mx.checkpoint with explicit LoRA + cache-array inputs for exact gradients."""
        flat = [p for lo in loras for p in (lo.lora_a, lo.lora_b)]
        c_arrs = list(c.cache) if layer.is_linear else [c.keys, c.values]
        k_ab = len(flat)

        def _step(x_in: mx.array, *rest: mx.array):
            ab, ca = rest[:k_ab], rest[k_ab:]
            saved = [(lo.lora_a, lo.lora_b) for lo in loras]
            for j, lo in enumerate(loras):
                lo.lora_a = ab[2 * j]
                lo.lora_b = ab[2 * j + 1]
            try:
                cc = (_State(ca[0], ca[1]) if layer.is_linear else _KV(ca[0], ca[1])).tiled(n)
                with self.on():
                    return layer(x_in, mask=None if layer.is_linear else "causal", cache=cc)
            finally:
                for lo, (sa, sb) in zip(loras, saved):
                    lo.lora_a, lo.lora_b = sa, sb

        return mx.checkpoint(_step)(x, *flat, *c_arrs)

    def prefix(
        self,
        ids: Sequence[int],
        event_region: tuple[int, int] | None = None,
        checkpoint: bool = False,
        eval_layers: bool = False,
    ) -> list:
        """Runs the prefix through the first `depth` layers; returns the per-layer caches (and the last hidden state).
        checkpoint=True: gradient-checkpoints each adapted layer (training through the prefix in 12 GB).
        eval_layers=True (inference only: no gradient may pass): each layer is materialized before the next
        (_settle)."""
        bb = self.backbone
        h = bb.embed_tokens(mx.array([int(t) for t in ids])[None])
        T = h.shape[1]
        fa_mask: Any = "causal" if T > 1 else None
        if self._cfg.bidirectional and event_region is not None:
            a, b = event_region
            i, j = mx.arange(T)[:, None], mx.arange(T)[None, :]
            fa_mask = (j <= i) | ((i >= a) & (i < b) & (j >= a) & (j < b))
            if eval_layers:
                mx.eval(fa_mask)
        caches = []
        layer_loras = self._layer_loras.m
        seen_adapted = False
        for idx, layer in enumerate(self.layers()):
            loras = layer_loras[idx] if idx < len(layer_loras) else []
            if checkpoint and self._switch.on:
                if not loras and not seen_adapted:
                    c = _State() if layer.is_linear else _KV()
                    h = mx.stop_gradient(_prefix_layer(layer, h, fa_mask, c))
                    caches.append(c.frozen())
                else:
                    seen_adapted = True
                    h, c = self._checkpoint_prefix_layer(layer, loras, h, fa_mask)
                    caches.append(c)
            else:
                c = _State() if layer.is_linear else _KV()
                h = _prefix_layer(layer, h, fa_mask, c, settle=eval_layers)
                if eval_layers:
                    _settle(h, c)
                caches.append(c)
        return caches

    def blocks(
        self, caches: list, blocks: Sequence[Sequence[int]], shared_prefix: bool = False, checkpoint: bool = False
    ) -> mx.array:
        """Logits of p(needed), one per block, each block continuing from its own copy of the prefix cache.
        shared_prefix=True: the full-attention layers read one prefix instead of n copies (same logits up to
        rounding)."""
        bb = self.backbone
        n, q = len(blocks), self._cfg.n_queries
        lens = [len(b) for b in blocks]
        L = q + max(lens)
        ids = mx.array([[int(t) for t in b] + [0] * (L - q - len(b)) for b in blocks])
        emb = bb.embed_tokens(ids)
        inf_q = self._inf_q.m
        qvec = inf_q[1] if (inf_q is not None and inf_q[0] == emb.dtype) else self.queries.astype(emb.dtype)
        x = mx.concatenate([mx.broadcast_to(qvec[None], (n, q, emb.shape[-1])), emb], axis=1)
        last = mx.array([q + k - 1 for k in lens])
        fa_mask = None
        if shared_prefix and n > 1 and not checkpoint:
            for layer, c in zip(self.layers(), caches):
                if (
                    not layer.is_linear
                    and isinstance(c, _KV)
                    and c.keys is not None
                    and c.offset > 0
                    and _supports_shared_prefix(layer)
                ):
                    fa_mask = _shared_prefix_mask(n, L, c.offset)
                    break
        # right padding only: causal attention and the recurrences never let a real position see a pad
        layer_loras = self._layer_loras.m
        for idx, (layer, c) in enumerate(zip(self.layers(), caches)):
            if checkpoint and self._switch.on:
                loras = layer_loras[idx] if idx < len(layer_loras) else []
                x = self._checkpoint_block_layer(layer, loras, x, c, n)
            elif (
                fa_mask is not None
                and not layer.is_linear
                and isinstance(c, _KV)
                and c.keys is not None
                and c.offset > 0
                and _supports_shared_prefix(layer)
            ):
                x = _shared_prefix_fa_layer(layer, x, c, fa_mask)
            else:
                x = layer(x, mask=None if layer.is_linear else "causal", cache=c.tiled(n))
        h = mx.take_along_axis(x, last[:, None, None], axis=1)[:, 0]
        return self.readout(self.norm(h.astype(mx.float32)))[:, 0]

    def __call__(
        self,
        lead: Sequence[int],
        events: Sequence[Sequence[int]],
        sep: Sequence[int],
        question: Sequence[int],
        subset: Sequence[int] | None = None,
        chunk: int | None = None,
        eval_chunks: bool = False,
        checkpoint_prefix: bool = False,
        checkpoint_blocks: bool = False,
    ) -> mx.array:
        """Logits, one per event (or per event of `subset`, in its order). The blocks always run through the adapter;
        the prefix too with config.prefix_adapter, else on the base weights with no gradient. chunk: blocks per batch
        (memory; the results do not depend on it). eval_chunks: materialize the prefix caches once and each chunk's
        logits as it finishes (inference only; keeps peak memory low)."""
        ids = [int(t) for t in lead]
        a = len(ids)
        for ev in events:
            ids += [int(t) for t in ev] + [int(t) for t in sep]
        b = len(ids)
        ids += [int(t) for t in question]
        if self._cfg.prefix_adapter:
            with self.on():
                caches = self.prefix(
                    ids, (a, b), checkpoint=checkpoint_prefix, eval_layers=eval_chunks and not checkpoint_prefix
                )
        else:
            caches = [c.frozen() for c in self.prefix(ids, (a, b), eval_layers=eval_chunks)]
        sel = list(range(len(events))) if subset is None else [int(i) for i in subset]
        step = chunk or len(sel)
        if step >= len(sel):
            with self.on():
                return self.blocks(caches, [events[k] for k in sel], checkpoint=checkpoint_blocks)
        if eval_chunks:
            _eval_caches(caches)
        # batches of similar length (less padding; blocks are independent, so the logits do not change), then back
        by_len = sorted(range(len(sel)), key=lambda j: len(events[sel[j]]))
        outs = []
        with self.on():
            for i in range(0, len(by_len), step):
                out = self.blocks(caches, [events[sel[j]] for j in by_len[i : i + step]], checkpoint=checkpoint_blocks)
                if eval_chunks:
                    mx.eval(out)
                outs.append(out)
        flat = mx.concatenate(outs)
        inv = mx.array(np.argsort(by_len))
        return flat[inv]

    # --- files -----------------------------------------------------------------------------------------------------

    def trainable(self) -> dict[str, mx.array]:
        from mlx.utils import tree_flatten

        return dict(tree_flatten(self.trainable_parameters()))

    def save(self, path: Path | str, meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(path), self.trainable())
        path.with_suffix(".json").write_text(
            json.dumps({"format": FORMAT, "config": asdict(self._cfg), **(meta or {})}, indent=1)
        )
        return path

    @staticmethod
    def read_config(path: Path | str) -> DecisionConfig:
        cfg = json.loads(Path(path).with_suffix(".json").read_text())["config"]
        return DecisionConfig(**{**cfg, "targets": tuple(cfg["targets"])})

    @classmethod
    def load(cls, backbone: Any, path: Path | str) -> DecisionMode:
        """The adapter at `path` (.safetensors, its config in the .json beside it), attached to the backbone."""
        dm = cls(backbone, cls.read_config(path)).attach()
        dm.load_weights(list(mx.load(str(path)).items()))
        return dm
