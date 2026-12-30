"""The recurrence of Qwen3.5's Gated DeltaNet layers in chunks (Yang et al., NeurIPS 2024, "Parallelizing Linear
Transformers with the Delta Rule over Sequence Length").

mlx-lm runs these layers with a Metal kernel, which has no gradient, and otherwise one token at a time. Within a chunk
of C tokens the updates come from one small triangular inverse and matrix products; only the state goes from chunk to
chunk. The same math as the loop: results differ by rounding. The judge trains with it, and without Metal everything
runs with it.

    S_t = g_t S_{t-1} + u_t k_t^T,   u_t = beta_t (v_t - g_t S_{t-1} k_t),   y_t = S_t q_t
With S_0 the chunk's incoming state and G_t = sum_{j <= t} log g_j:
    (I + A) U = diag(beta) V - diag(beta e^G) K S_0^T,   A[t, j] = beta_t e^{G_t - G_j} (k_t . k_j) for j < t"""

from __future__ import annotations

from contextlib import contextmanager

import mlx.core as mx
from mlx_lm.models import gated_delta

CHUNK = 64  # a power of two (the inversion halves it)
MIN_TOKENS = 16  # shorter inputs (a decoding step) keep the loop
LOOP = gated_delta.gated_delta_ops


def inv_unit_lower(M: mx.array) -> mx.array:
    """Inverse of unit lower-triangular matrices [..., n, n], n a power of two, by halves:
    [[A, 0], [B, D]]^-1 = [[A^-1, 0], [-D^-1 B A^-1, D^-1]]."""
    if M.ndim != 3:
        return inv_unit_lower(M.reshape(-1, *M.shape[-2:])).reshape(M.shape)
    n = M.shape[-1]
    if n == 1:
        return mx.ones_like(M)
    h, b0 = n // 2, M.shape[0]
    both = inv_unit_lower(mx.concatenate([M[:, :h, :h], M[:, h:, h:]], axis=0))
    a, d = both[:b0], both[b0:]
    b = -(d @ M[:, h:, :h] @ a)
    return mx.concatenate([mx.concatenate([a, mx.zeros_like(b)], axis=-1), mx.concatenate([b, d], axis=-1)], axis=-2)


def chunked(q, k, v, g, beta, state=None, mask=None, C: int = CHUNK):
    """In place of mlx_lm's gated_delta_ops: q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv]; g, beta [B, T, Hv]; state [B, Hv,
    Dv, Dk]."""
    B, T, Hk, Dk = q.shape
    H, Dv = v.shape[-2:]
    if g.ndim != 3 or T < MIN_TOKENS or mask is not None:
        return LOOP(q, k, v, g, beta, state, mask)
    dtype, f32 = q.dtype, mx.float32
    if H > Hk:
        q, k = mx.repeat(q, H // Hk, -2), mx.repeat(k, H // Hk, -2)
    N = -(-T // C)
    pad = [
        (0, 0),
        (0, N * C - T),
        (0, 0),
    ]  # padded steps have k = v = beta = 0 and g = 1: they leave the state as it was

    def split(x):
        return mx.pad(x, [*pad, (0, 0)]).astype(f32).transpose(0, 2, 1, 3).reshape(B, H, N, C, -1)

    q, k, v = split(q), split(k), split(v)
    lg, bt = (
        mx.pad(x, pad).transpose(0, 2, 1).reshape(B, H, N, C)
        for x in (mx.log(mx.maximum(g.astype(f32), 1e-30)), beta.astype(f32))
    )
    G = mx.cumsum(lg, axis=-1)
    within = mx.tril(mx.ones((C, C), dtype=mx.bool_))
    decay = mx.exp(mx.where(within, G[..., :, None] - G[..., None, :], -mx.inf))  # e^{G_t - G_j} for j <= t, else 0
    A = mx.where(mx.tril(within, k=-1), bt[..., :, None] * decay * (k @ k.swapaxes(-1, -2)), 0.0)
    inv, eG = inv_unit_lower(mx.eye(C, dtype=f32) + A), mx.exp(G)
    W, Kc = inv @ (bt[..., None] * v), inv @ ((bt * eG)[..., None] * k)
    QK, Qg = (q @ k.swapaxes(-1, -2)) * decay, eG[..., None] * q
    tail, last = mx.exp(G[..., -1:] - G)[..., None] * k, mx.exp(G[..., -1])[..., None, None]
    S = mx.zeros((B, H, Dv, Dk), dtype=f32) if state is None else state.astype(f32)
    ys = []
    for c in range(N):
        St = S.swapaxes(-1, -2)
        U = W[:, :, c] - Kc[:, :, c] @ St
        ys.append(Qg[:, :, c] @ St + QK[:, :, c] @ U)
        S = last[:, :, c] * S + U.swapaxes(-1, -2) @ tail[:, :, c]
    return mx.concatenate(ys, axis=2)[:, :, :T].transpose(0, 2, 1, 3).astype(dtype), S


def install() -> None:
    """Without Metal, use the chunks for every read. With Metal, nothing changes."""
    if not mx.metal.is_available():
        gated_delta.gated_delta_ops = chunked


@contextmanager
def differentiable(layers):
    """The recurrent layers among `layers` run in chunks, not with the kernel."""
    recurrent, before = [x.linear_attn for x in layers if x.is_linear], gated_delta.gated_delta_ops
    for m in recurrent:
        m.train()  # mlx-lm: no kernel in training mode
    gated_delta.gated_delta_ops = chunked
    try:
        yield
    finally:
        gated_delta.gated_delta_ops = before
        for m in recurrent:
            m.eval()
