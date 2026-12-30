"""Runs that stop and start again: nothing is lost, repeated or mixed."""

import numpy as np
import pytest

from which_bridges import hosted
from which_bridges.data import read_rows, resume_rows
from which_bridges.hosted import HostedJudge
from which_bridges.pool import Pool
from which_bridges.reader import string_match


def test_a_row_cut_off_by_a_stopped_run_is_dropped(tmp_path):
    out = tmp_path / "loop.jsonl"
    assert resume_rows(out, {"head": None}) == []
    out.write_text('{"id": 1}\n{"id": 2, "rou')
    assert resume_rows(out, {"head": None}) == [{"id": 1}]
    assert out.read_text() == '{"id": 1}\n'  # the next row starts on its own line


def test_a_file_made_with_other_settings_is_refused(tmp_path):
    out = tmp_path / "loop.jsonl"
    resume_rows(out, {"head": "a", "N": (100, 20)})
    out.write_text('{"id": 1}\n')
    assert resume_rows(out, {"head": "a", "N": (100, 20)}) == [{"id": 1}]
    with pytest.raises(SystemExit, match="head"):
        resume_rows(out, {"head": "b", "N": (100, 20)})
    assert read_rows(out) == [{"id": 1}]


def test_paid_answers_survive_another_requests_failure(tmp_path, monkeypatch):
    monkeypatch.setitem(hosted.PROVIDERS["d1"], "questions", 1)
    pool, asked = Pool({"ids": np.arange(4), "off": np.arange(5), "passage": np.array([0, 0, 1, 1])}), []

    def provider(broken):
        def post(body):
            (event,) = body["questions"]
            if event == broken:
                raise SystemExit("HTTP 500")
            asked.append(event)
            return {"answers": {event: {"noul": 0.9}}, "usage": {"input_tokens": 1000}}

        return post

    def ask(broken=None):
        judge = HostedJudge(
            "d1.3-ultra", pool, lambda ids: "text", tmp_path / "loop.jsonl", workers=1, post=provider(broken)
        )
        return judge.for_question({"id": "q", "question": "?"})([0, 1, 2, 3])

    with pytest.raises(SystemExit):
        ask(broken="e3")
    ask()
    assert asked == ["e0", "e1", "e2", "e3"]  # each paid for once


def test_a_gold_answer_that_normalizes_to_nothing_matches_nothing():
    assert not string_match("no idea", ["The"]) and string_match("It was Osk.", ["The", "osk"])
