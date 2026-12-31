"""The decision pass and its training on a tiny random Qwen3.5."""

import random

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from conftest import make_model
from mlx.utils import tree_flatten

from which_bridges import recurrence
from which_bridges.decision_mode import DecisionConfig, DecisionMode, backbone_of
from which_bridges.judge_train import evaluate, loss_and_grad, lr_at, sample_blocks, soft_loss, split

LEAD, SEP, Q = [20, 21], [3], [40, 41, 42]
EVENTS = [[50, 51, 52], [60, 61], [70, 71, 72, 73]]
IDS = LEAD + [t for e in EVENTS for t in e + SEP] + Q
REGION = (len(LEAD), len(IDS) - len(Q))


def attach(m, moved=True, **kw):
    dm = DecisionMode(
        backbone_of(m),
        DecisionConfig(**{"depth": 8, "first_adapted": 3, "rank": 4, "alpha": 4.0, "n_queries": 2, **kw}),
    ).attach()
    if moved:  # a non-trivial adapter
        mx.random.seed(1)
        for lo in dm.loras:
            lo.lora_b = mx.random.normal(lo.lora_b.shape) * 0.05
        dm.readout.weight = mx.random.normal(dm.readout.weight.shape) * 0.1
        mx.eval(dm.trainable_parameters())
    return dm


def test_a_block_from_the_cache_equals_one_pass():
    m = make_model()
    dm = attach(m, bidirectional=False)
    got, bb = dm(LEAD, EVENTS, SEP, Q), dm.backbone
    for k, e in enumerate(EVENTS):
        x = mx.concatenate(
            [
                bb.embed_tokens(mx.array(IDS)[None]),
                dm.queries.astype(mx.float32)[None],
                bb.embed_tokens(mx.array(e)[None]),
            ],
            axis=1,
        )
        with dm.on():
            for layer in dm.layers():
                x = layer(x, mask=None if layer.is_linear else "causal", cache=None)
        np.testing.assert_allclose(
            float(got[k]), float(dm.readout(dm.norm(x[:, -1].astype(mx.float32)))[0, 0]), atol=2e-4
        )


def test_a_block_does_not_see_the_other_blocks():
    dm = attach(make_model())
    with dm.on():
        caches = dm.prefix(IDS, REGION)
        a, b = (
            np.array(dm.blocks(caches, EVENTS)),
            np.array(dm.blocks(caches, [EVENTS[0], [80, 81, 82, 83, 84], EVENTS[2]])),
        )
    np.testing.assert_allclose(a[[0, 2]], b[[0, 2]], atol=1e-5)
    assert abs(a[1] - b[1]) > 1e-6


@pytest.mark.parametrize("quantize", [False, True])
def test_off_is_the_base_model_byte_for_byte(quantize):
    m = make_model(quantize=quantize)
    ids = mx.array(IDS)[None]
    base = np.array(m(ids))
    dm = attach(m)
    assert np.array_equal(np.array(m(ids)), base)
    with dm.on():
        assert not np.allclose(np.array(m(ids)), base)
    dm.detach()
    assert np.array_equal(np.array(m(ids)), base)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_only_a_bidirectional_prefix_looks_ahead(bidirectional):
    dm = attach(make_model(), bidirectional=bidirectional)

    def keys8(later):
        ids = LEAD + EVENTS[0] + SEP + EVENTS[1] + SEP + later + SEP + Q
        with dm.on():
            k = np.array(dm.prefix(ids, (len(LEAD), len(ids) - len(Q)))[7].keys)
        return k[:, :, len(LEAD) : len(LEAD) + 3], k[:, :, -len(Q) :]

    (first1, q1), (first2, q2) = keys8([70, 71, 72, 73]), keys8([90, 91, 92, 93])
    assert not np.allclose(q1, q2)  # the question sees every event
    assert np.allclose(first1, first2) != bidirectional


@pytest.mark.parametrize("quantize", [False, True])
def test_chunks_subsets_and_the_inference_path_give_the_same_logits(quantize):
    dm = attach(make_model(quantize=quantize))
    ref = np.array(dm(LEAD, EVENTS, SEP, Q))
    np.testing.assert_allclose(np.array(dm(LEAD, EVENTS, SEP, Q, subset=[2, 0])), ref[[2, 0]], atol=1e-4)
    dm.prepare_inference()
    for chunk in (1, 2, 32):
        np.testing.assert_allclose(np.array(dm(LEAD, EVENTS, SEP, Q, chunk=chunk, eval_chunks=True)), ref, atol=1e-4)


def test_save_and_load(tmp_path):
    m = make_model()
    dm = attach(m)
    ref = np.array(dm(LEAD, EVENTS, SEP, Q))
    dm.save(tmp_path / "d.safetensors", {"note": "test"})
    dm.detach()
    again = DecisionMode.load(backbone_of(m), tmp_path / "d.safetensors")
    np.testing.assert_allclose(np.array(again(LEAD, EVENTS, SEP, Q)), ref, atol=1e-5)


@pytest.mark.parametrize("quantize", [False, True])
def test_checkpointed_gradients_equal_the_plain_ones(quantize):
    dm = attach(make_model(quantize=quantize))
    p, w = mx.array([0.9, 0.1, 0.6]), mx.ones(3)
    out = []
    for ckpt in (False, True):

        def loss_of(d, ckpt=ckpt):
            return soft_loss(d(LEAD, EVENTS, SEP, Q, checkpoint_prefix=ckpt), p, w)

        loss, g = nn.value_and_grad(dm, loss_of)(dm)
        out.append((float(loss), {k: np.array(v) for k, v in tree_flatten(g)}))
    (l0, g0), (l1, g1) = out
    assert l0 == pytest.approx(l1, abs=1e-5) and set(g0) == set(g1) and np.abs(g0["loras.0.lora_a"]).sum() > 0
    for k in g0:
        np.testing.assert_allclose(g1[k], g0[k], atol=1e-4, rtol=1e-3, err_msg=k)


def test_split_is_fixed_and_keeps_the_held_out_reads_apart():
    rows = [{"id": f"q{i:03d}", "val": i % 10 == 0} for i in range(100)]
    tr, va, held = split(rows)
    assert (len(tr), len(va), len(held)) == (81, 9, 10) and split(rows[::-1])[1] == va
    assert not {r["id"] for r in tr} & {r["id"] for r in va + held}


def test_sampled_blocks_estimate_the_whole_reads_loss():
    p, loss = np.array([0.9, 0.8] + [0.05] * 28), np.arange(30.0)
    rng, est = random.Random(0), []
    for _ in range(4000):
        i, w = sample_blocks(p, 8, rng)
        assert len(set(i)) == 8 and {0, 1} <= set(i)
        est.append((loss[i] * w).sum() / w.sum())
    assert np.mean(est) == pytest.approx(loss.mean(), rel=0.02)
    assert sample_blocks(p[:5], 8, rng)[0] == [0, 1, 2, 3, 4]
    for one_sided in (np.full(20, 0.05), np.full(20, 0.9)):  # no event above, or none below, the threshold
        assert sample_blocks(one_sided, 8, rng)[1].tolist() == [1.0] * 8


def test_schedule_and_measures():
    lrs = [lr_at(s, 100, 1e-4, 5e-6, 0.05) for s in range(100)]
    assert lrs[0] == pytest.approx(2e-5) and max(lrs) == pytest.approx(1e-4) and lrs[-1] < 6e-6
    r = {
        "id": "a",
        "events": [3, 7],
        "tokens": [[0] * 100, [0] * 200],
        "p": [0.2, 0.9],
        "chain": [0, 1],
        "ev_gold": [[3], None],
        "passage": {3: 0, 7: 1},
    }
    m = evaluate([r], {"a": np.array([0.2, 0.7])})
    assert m["brier"] == pytest.approx(0.02) and m["every@150"] == 0.0 and m["every@300"] == 1.0


def test_the_recurrent_layers_train_without_the_metal_kernel(monkeypatch):
    """The kernel has no gradient, also not when a checkpointed layer runs again; reading with the judge keeps using
    it."""
    from mlx_lm.models import qwen3_5

    used, update = [], qwen3_5.gated_delta_update
    monkeypatch.setattr(
        qwen3_5,
        "gated_delta_update",
        lambda *a, use_kernel=True, **kw: used.append(use_kernel) or update(*a, use_kernel=use_kernel, **kw),
    )
    dm = attach(make_model())
    loss, g = loss_and_grad(dm)(LEAD, EVENTS, SEP, Q, mx.array([1.0, 0.0]), [0, 2], mx.array([1.0, 1.0]))
    mx.eval(loss, g)
    assert used and not any(used) and any(float(mx.abs(v).max()) > 0 for _, v in tree_flatten(g))
    used.clear()
    mx.eval(dm(LEAD, EVENTS, SEP, Q))
    assert used and all(used)


@pytest.mark.parametrize("T", [16, 64, 150])
def test_the_chunked_recurrence_equals_the_loop_and_its_gradient(T):
    mx.random.seed(T)
    q, k = (0.3 * mx.random.normal((2, T, 2, 32)) for _ in range(2))
    v, g, beta = (
        mx.random.normal((2, T, 4, 8)),
        mx.random.uniform(0.6, 1.0, (2, T, 4)),
        mx.random.uniform(0.0, 1.0, (2, T, 4)),
    )
    state = 0.1 * mx.random.normal((2, 4, 8, 32))
    for a, b in zip(recurrence.chunked(q, k, v, g, beta, state), recurrence.LOOP(q, k, v, g, beta, state)):
        np.testing.assert_allclose(np.array(a), np.array(b), atol=2e-4)

    def of(f):
        return mx.grad(lambda *x: sum((y * y).sum() for y in f(*x)), argnums=(0, 1, 2, 3, 4, 5))(
            q, k, v, g, beta, state
        )

    for a, b in zip(of(recurrence.chunked), of(recurrence.LOOP)):
        np.testing.assert_allclose(np.array(a), np.array(b), atol=2e-3 * float(mx.abs(b).max()))


@pytest.mark.parametrize("before", [recurrence.LOOP, recurrence.chunked])  # as with Metal, and as without it
def test_training_leaves_the_loop_as_it_was(monkeypatch, before):
    from mlx_lm.models import gated_delta

    monkeypatch.setattr(gated_delta, "gated_delta_ops", before)
    dm = attach(make_model())
    with recurrence.differentiable(dm.layers()):
        assert gated_delta.gated_delta_ops is recurrence.chunked
    assert gated_delta.gated_delta_ops is before and not any(x.linear_attn.training for x in dm.layers() if x.is_linear)
