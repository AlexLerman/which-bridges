"""The hosted judges' client, with a stand-in for the provider: nothing is sent."""

import json

import numpy as np
import pytest

from which_bridges import hosted
from which_bridges.hosted import Blocked, HostedJudge
from which_bridges.pool import Pool

TEXTS = [
    "Document: Mill\n\nBuilt by Verlo.",
    " It stands near Osk.",
    "Document: Tarn\n\nVerlo came from Tarn.",
    " A bad event.",
]
Q = {"id": "q", "question": "Who built the mill?"}


def judge(tmp_path, post, model="d1.3-ultra", **kw):
    pool = Pool({"ids": np.arange(4), "off": np.arange(5), "passage": np.array([0, 0, 1, 1])})
    return HostedJudge(
        model, pool, lambda ids: "".join(TEXTS[int(i)] for i in ids), tmp_path / "loop.jsonl", post=post, **kw
    )


def provider(sent):
    def post(body):
        sent.append(body)
        if any("A bad event" in x["instructions"] for x in body["questions"].values()):
            raise Blocked
        return {
            "answers": {k: {"noul": 0.9 if k == "e0" else 0.2} for k in body["questions"]},
            "usage": {"input_tokens": 1000},
        }

    return post


def test_events_are_judged_alone_with_titles_context_and_a_cache(tmp_path):
    sent = []
    ask = judge(tmp_path, provider(sent)).for_question(Q)

    def p(lg):
        return 1 / (1 + np.exp(-lg))

    assert p(ask([0, 1])) == pytest.approx([0.9, 0.2]) and "Context" not in sent[0]["state"]
    assert sent[0]["questions"]["e1"]["instructions"].endswith("Document: Mill\n\nIt stands near Osk.")
    assert p(ask([0, 1, 2, 3])) == pytest.approx([0.9, 0.2, 0.2, hosted.CLIP])  # the blocked event alone gets nothing
    assert sent[1]["state"].index("[1] Document: Mill\n\nBuilt") < sent[1]["state"].index(
        "[2] Document: Mill\n\nIt stands"
    )
    n = len(sent)
    again = judge(tmp_path, provider(sent)).for_question(Q)
    assert (
        p(again([0, 1])) == pytest.approx([0.9, 0.2]) and len(again([0, 1, 2, 3])) == 4 and len(sent) == n
    )  # all from the cache
    assert sum(json.loads(x)["usd"] for x in open(tmp_path / "loop.jsonl.hosted_usage.jsonl")) > 0


def test_requests_hold_the_providers_number_of_events(tmp_path, monkeypatch):
    monkeypatch.setitem(hosted.PROVIDERS["gemini"], "questions", 2)
    sent = []
    judge(tmp_path, provider(sent), "gemini-decision-2").for_question(Q)([0, 1, 2])
    assert sorted(len(b["questions"]) for b in sent) == [1, 2] and all("input" in b for b in sent)


def test_it_stops_at_the_budget_and_without_a_key(tmp_path, monkeypatch):
    sent = []
    with pytest.raises(SystemExit):
        judge(tmp_path, provider(sent), max_usd=1e-9).for_question(Q)([0])
    assert not sent
    monkeypatch.delenv("LIQUID_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        judge(tmp_path, None)
    with pytest.raises(SystemExit):
        judge(tmp_path, None, "other-model")


def test_block_errors():
    assert (
        hosted.block_code(json.dumps({"error": {"code": "content_blocked"}}))
        and not hosted.block_code("oops")
        and not hosted.block_code('{"error": {"code": 400}}')
    )
