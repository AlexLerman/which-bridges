"""The loop, its words, features and cuts on a toy pool."""

import json
import math
from collections import Counter

import numpy as np
import pytest

from which_bridges import words as W
from which_bridges.cuts import cut
from which_bridges.features import FEATURES, GROUPS, TextFeatures, design, position_features, shuffled_place
from which_bridges.head import BridgeHead, FusionHead, fuse_ranks, load_head
from which_bridges.loop import LoopConfig, check_hop_mix, run_question
from which_bridges.measures import arm_view, cut_budget, hops_kept, question_measures, recall_at
from which_bridges.pool import Pool, map_gold, passage_pool
from which_bridges.text import cut_events, event_words

GOLD = {"chain": [2, 10, 15], "ev_gold": [[4], [21], [30]]}


SMALL = LoopConfig(K=1, L=20, N=(3, 2), keep=4)


def ask(world, cfg=SMALL, good=(4, 21, 30), read=(1, 4, 9), **kw):
    pool, words, tok, _ = world
    q = {"id": "q", "read": list(read), "words": words.word_seq(tok.encode("who built the mill")), **GOLD}
    return run_question(
        q, lambda ev: [3.0 - 0.01 * e if e in good else -3.0 - 0.01 * e for e in ev], pool, words, cfg, **kw
    )[0]


def test_event_words_and_cut():
    assert event_words([" Ann", "-Ver", "lo's", " mill"]) == [(0, "ann"), (1, "verlo"), (2, "s"), (3, "mill")]
    ids = [1, 1, 9, 1, 1, 9, 1, 1, 1]  # 9 ends a sentence
    assert cut_events(ids, {9}, sentences=1, min_tokens=2) == [[1, 1, 9], [1, 1, 9], [1, 1, 1]]
    assert cut_events([1] * 10, {9}, max_tokens=4, min_tokens=2) == [[1] * 4, [1] * 4, [1] * 2]


def test_idf_hub_and_bm25(world):
    assert W.idf_of(2, 100, 0.01) == pytest.approx(math.log(101 / 3))
    assert W.idf_of(3, 100, 0.01) == 0.0  # a hub: df > max(2, 1)
    pool, words, _, texts = world
    bm = W.BM25Words(words, pool)
    sc, n, avg = bm.scores("mill verlo"), pool.E, np.mean([len(t.split()) for t in texts])
    docs = [Counter(t.split()) for t in texts]
    for e in (4, 5, 21, 33, 0):
        want = 0.0
        for w in ("mill", "verlo"):
            df, tf = sum(w in d for d in docs), docs[e][w]
            want += (
                math.log(1 + (n - df + 0.5) / (df + 0.5))
                * tf
                * 2.2
                / (tf + 1.2 * (0.25 + 0.75 * sum(docs[e].values()) / avg))
            )
        assert sc[e] == pytest.approx(want)
    assert bm.top("mill", 2)[0][1] >= bm.top("mill", 2)[1][1]


def test_hybrid_round0_is_reciprocal_rank_fusion(world):
    pool, words, _, _ = world
    V = np.eye(40, dtype=np.float32)
    h = W.HybridWords(W.BM25Words(words, pool), V, lambda text: V[30])
    top = dict(h.top("mill", 40))
    order = [e for e, _ in W.BM25Words(words, pool).top("mill", 40)]
    assert top[30] == pytest.approx(1 / 61 + 1 / (61 + order.index(30)))


def test_the_loop_follows_the_words_hop_by_hop(world):
    rounds = ask(world)
    assert (
        rounds[1]["seeds"] == [4]
        and set(rounds[1]["new"]) >= {5, 21}
        and rounds[2]["seeds"] == [21]
        and 30 in rounds[2]["new"]
    )
    assert rounds[0]["pool"] == [1, 4, 9] and rounds[2]["pool"] == sorted(rounds[2]["pool"])
    ranking, last, lg = arm_view(rounds, "J2")
    assert (
        ranking[:3] == [4, 21, 30]
        and hops_kept(GOLD["chain"], GOLD["ev_gold"], cut_budget(last, lg, world[0].length, 14), world[0].passage)
        == [True] * 3
    )
    m = question_measures({"rounds": rounds, **GOLD}, world[0])
    assert m["E0"]["every@600"] == 0 and m["J2"]["every@600"] == 1 and m["J2"]["R@5"] == 1


def test_a_word_of_the_question_is_no_bridge(world):
    pool, words, _, _ = world
    units, _, excluded = W.seed_units(pool, words, [4], {words.vocab["mill"]})
    assert excluded == {words.vocab["mill"]} and words.vocab["verlo"] in units
    assert not any(33 in r["new"] for r in ask(world))  # reached by "mill" only


def test_live_units_dedup_and_seed_neighbours(world):
    def U(ev, idf=1.0):
        return W.Unit(np.array([0]), np.array(ev), np.ones(len(ev), np.int64), idf)

    units = {0: U([1, 2], 3.0), 1: U([1, 3], 2.0), 2: U([1, 3]), 3: U([1, 4], 0.5)}
    seed_of = np.array([1])
    act = W.activate([1], {1: 0.0}, seed_of, units, set(), {})
    assert [c for c, _ in act] == [0, 1, 2, 3]
    assert [c for c, _ in W.activate([1], {1: 0.0}, seed_of, units, set(), {}, judged={1, 2})] == [
        1,
        2,
        3,
    ]  # live: 0 is spent
    assert [c for c, _ in W.take_top(act, units, 2, {1}, dedup=True)] == [0, 1]
    assert [c for c, _ in W.take_top(act, units, 3, {1}, dedup=True)] == [0, 1, 3]  # 2 reaches what 1 does
    pool = world[0]
    assert W.seed_events(pool, [4, 21], 1) == ([4, 21, 5, 20], [4, 21, 4, 21])  # neighbours count for their seed


def test_expansion_interleaves_and_stops_at_n():
    pool = Pool({"ids": np.zeros(60), "off": np.arange(7) * 10, "passage": np.zeros(6)})

    def U(ev, c):
        return W.Unit(np.array([0]), np.array(ev), np.array(c), 1.0)

    units = {0: U([1, 2, 3], [1, 3, 1]), 1: U([2, 4, 5], [1, 1, 2])}
    assert W.expand([(0, 2.0), (1, 1.0)], units, {}, {1}, pool, 3, 1.2, 0.75) == [2, 5, 3]


# --- features and the head --------------------------------------------------------------------------------------------


def save_head(path, weight: dict, position=None, names=FEATURES):
    coef = np.zeros(2 * len(names))
    for n, v in weight.items():
        coef[list(names).index(n)] = v
    m = {"mean": np.zeros(len(coef)), "scale": np.ones(len(coef)), "coef": coef, "intercept": np.float64(0)}
    np.savez(
        path,
        names=np.array(names),
        ids=np.array(["t"]),
        fold=np.array([0]),
        **{f"{k}_{n}": v for k in ("f0", "full") for n, v in m.items()},
        **({"position": np.array(position)} if position else {}),
    )
    return path


def test_candidates_leave_the_loop_unchanged_and_label_open_hops(world):
    c: dict = {}
    text = TextFeatures(world[0], world[1], dense=False)
    assert ask(world, candidates=c, text=text) == ask(world)
    assert c["r1_X"].shape == (len(c["r1_ev"]), 28) and c["r1_seeds"].tolist() == [4]
    assert dict(zip(c["r1_ev"].tolist(), c["r1_hop"].tolist())) == {5: -1, 21: 1} and c["r1_open"].tolist() == [1, 2]
    assert not set(c["r1_ev"]) & {1, 4, 9}  # judged events are no candidates


def test_the_head_replaces_the_expansion_and_brings_its_layout(world, tmp_path):
    head = BridgeHead(save_head(tmp_path / "h.npz", {"dt_seed": 1.0}))
    assert head.layout == "corpus"  # a head without the key
    rounds = ask(world, LoopConfig(K=1, N=(1, 1), keep=4, dedup=True), head=head)
    assert rounds[1]["new"] == [21]  # the farthest candidate from seed 4
    free = BridgeHead(save_head(tmp_path / "f.npz", {"dt_seed": -1.0}, "passage"))
    c: dict = {}
    assert ask(world, LoopConfig(K=1, N=(1, 1), keep=4, dedup=True), head=free, candidates=c)[1]["new"] == [5]
    assert np.expm1(c["r1_X"][:, FEATURES.index("dt_seed")]).round().tolist() == [1, 50]
    with pytest.raises(ValueError):
        BridgeHead(save_head(tmp_path / "x.npz", {}, "elsewhere"))


def test_a_fusion_sums_reciprocal_ranks(world):
    X = np.zeros((3, len(FEATURES)))
    at = FEATURES.index
    X[:, at("max_act")], X[:, at("q_bm25")], X[:, at("dt_seed")], X[:, at("seed_w")] = (
        [2, 2, 1],
        [0, 1, 5],
        [3, 1, 1],
        [1, 1, 1],
    )

    def r(*ranks):
        return sum(1 / (60 + x) for x in ranks)

    assert FusionHead("fusion:words").score("q", X) == pytest.approx(
        [r(1, 3), r(2, 2), r(3, 1)]
    )  # a tie: the earlier event
    assert FusionHead("fusion:no_embedder").score("q", X) == pytest.approx(
        [r(1.5, 3, 3, 2), r(1.5, 2, 1.5, 2), r(3, 1, 1.5, 2)]
    )  # nearer is better
    assert fuse_ranks(X[:0], FEATURES, FusionHead.WORDS, True).shape == (0,)
    assert [FusionHead(n).dense for n in FusionHead.SIGNALS] == [True, True, False, False]
    with pytest.raises(SystemExit):
        load_head("fusion:7")
    cfg = LoopConfig(K=1, N=(1, 1), keep=4, dedup=True)
    assert ask(world, cfg, head=load_head("fusion:words"), text=TextFeatures(world[0], world[1], dense=False))[1][
        "new"
    ][0] in (5, 21)


def test_a_shuffled_pool_changes_the_reading_order_and_the_distances(world, tmp_path):
    from which_bridges.loop import in_order_of

    place, seen = shuffled_place(world[0].passage, 1), []
    judge = in_order_of(place, lambda ev: seen.append(ev) or [10.0 * e for e in ev])
    assert judge([1, 4, 9, 21]).tolist() == [10.0, 40.0, 90.0, 210.0]
    assert [place[e] for e in seen[0]] == sorted(place[e] for e in seen[0]) and seen[0] != [1, 4, 9, 21]
    head, c = BridgeHead(save_head(tmp_path / "h.npz", {"dt_seed": 1.0})), {}
    ask(world, LoopConfig(K=1, N=(1, 1), keep=4, dedup=True), head=head, candidates=c, place=place)
    assert np.expm1(c["r1_X"][:, FEATURES.index("dt_seed")]).round().tolist() == [
        abs(place[e] - place[4]) for e in (5, 21)
    ]


def test_groups_cover_the_28_features():
    assert sorted(f for g in GROUPS.values() for f in g) == sorted(FEATURES) and len(FEATURES) == 28


def test_the_order_free_layout_ignores_the_order_of_the_passages():
    passage = np.repeat(np.arange(12), 3)
    ev, seeds = np.array([1, 2, 10, 30]), np.array([0, 9])
    place = shuffled_place(passage, 4)
    assert (
        sorted(place) == list(range(36)) and (np.diff(place)[np.diff(passage) == 0] == 1).all()
    )  # passages stay whole
    a = position_features(ev, seeds, passage, "passage")
    assert np.array_equal(a, position_features(ev, seeds, passage, "passage", place))
    assert not np.array_equal(
        position_features(ev, seeds, passage, "corpus"), position_features(ev, seeds, passage, "corpus", place)
    )
    assert (
        np.expm1(a[:, 0]).round().tolist() == [1, 2, 1, 50]
        and a[0, 1:].tolist() == [1, 1, 1, 1]
        and a[1, 1:].tolist() == [0, 1, 1, 1]
    )


def test_phrases_need_adjacent_words_in_one_event(world):
    from which_bridges.features import ngram_table, phrase_best

    pool, words, _, _ = world
    seq = np.array([words.vocab[w] for w in ("came", "from", "tarn", "lies")])
    best = phrase_best(words, pool, np.array([21, 30, 5]), ngram_table([seq], words.idf, 2, len(words.vocab)), 2)
    assert best[0] == pytest.approx(words.idf[seq[:3]][:2].sum(), rel=0.5) and best[1] > 0 and best[2] == 0


def test_design_scales_within_the_list():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    assert design(X).tolist() == [[1, 5, -1, 0], [3, 5, 1, 0]] and design(X[:0]).shape == (0, 4)


# --- cuts, passages, subsets ------------------------------------------------------------------------------------------


def test_cuts(world):
    pool = world[0]
    rounds = [{"pool": [2, 3, 4, 20, 21, 30], "logits": [0, 1, 5, -1, 4, 3]}]
    by = pool.by_passage()
    assert cut("k5", rounds, "J2", pool, by) == [2, 3, 4, 21, 30]
    assert cut("p5", rounds, "J2", pool, by) == [2, 3, 4, 5, 20, 21, 30, 31]
    assert cut("bsel", rounds, "J2", pool, by, budget=9) == [3, 4]  # 21 and 30 would pass the budget, 3 still fits
    pp = Pool(passage_pool(pool)[0])
    assert cut("p5", [{"pool": [2, 10], "logits": [1, 2]}], "J2", pp, by) == [4, 5, 20, 21]


def test_a_passage_pool_keeps_every_token(world):
    pool = world[0]
    arrays, unit = passage_pool(pool)
    p = Pool(arrays)
    assert p.E == 20 and p.tokens(2) == pool.tokens(4) + pool.tokens(5) and unit[5] == 2
    assert map_gold({"chain": [2], "ev_gold": [[4, 5], None]}, unit, lambda c: c)["ev_gold"] == [[2], None]
    with pytest.raises(ValueError):
        passage_pool(Pool({"ids": np.zeros(2), "off": [0, 1, 2], "passage": [1, 0]}))


def test_recall_counts_distinct_passages():
    passage = np.array([0, 0, 1, 2, 2])
    assert recall_at([0, 2], [0, 1, 2, 3], passage, 2) == (0.5, False) and recall_at(
        [0, 2], [0, 1, 2, 3], passage, 3
    ) == (1.0, True)
    assert hops_kept([0, 2], [[1], None], [1, 3], passage) == [True, True]


def test_a_subset_must_keep_the_hop_mix():
    full = [{"chain": [0] * h} for h in [2] * 518 + [3] * 316 + [4] * 166]
    with pytest.raises(SystemExit):
        check_hop_mix(full, full[:300])
    check_hop_mix(full, full[:300], any_mix=True)
    check_hop_mix(full, full[:155] + full[518:613] + full[834:884])
    check_hop_mix(full, full[:5])


def test_the_shipped_heads_and_lists_load():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for f in sorted((root / "heads").glob("*.npz")):
        a, b = BridgeHead(f), BridgeHead(root / "heads/order_free" / f.name)
        assert (a.layout, b.layout) == ("corpus", "passage") and set(a.names) == set(b.names) and a.fold == b.fold
        assert a.score("x", np.zeros((3, 28))).shape == (3,)
    ids = json.loads((root / "data/musique_weighted300_ids.json").read_text())
    assert Counter(i[0] for i in ids) == {"2": 155, "3": 95, "4": 50}
