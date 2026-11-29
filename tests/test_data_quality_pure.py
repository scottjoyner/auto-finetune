"""Hermetic tests for the pure scoring helpers in :mod:`src.data_quality`.

No filesystem, network, or wall-clock access. The module clock is frozen with a
fixture so freshness bands and batch timestamps are deterministic, and every
input is an in-memory dict built by a helper below.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from src import data_quality as DQ

_NOW = 1_767_225_600  # fixed instant (2026-01-01T00:00:00Z)
_DAY = 86400


@pytest.fixture
def frozen_time(monkeypatch):
    """Freeze only this module's clock; leave the global ``time`` module alone."""
    monkeypatch.setattr(DQ, "time", SimpleNamespace(time=lambda: _NOW))
    return _NOW


def raw_session(**overrides):
    """A well-formed raw (parts-shaped) session with no external dependencies."""
    session = {
        "session_id": "s1",
        "source": "opencode",
        "time_created": _NOW,
        "messages": [
            {"role": "user", "parts": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "parts": [{"type": "text", "text": "hello"}]},
        ],
    }
    session.update(overrides)
    return session


def marginal_session(session_id: str):
    """A session that barely passes the gate; duplicating it drops it below it."""
    return {
        "session_id": session_id,
        "source": "unknown-source",
        "messages": [{"role": "user"}, {"role": "assistant"}],
    }


# --- score_session ---------------------------------------------------------


def test_score_session_raw_perfect_score(frozen_time):
    score = DQ.score_session(raw_session())
    assert score.session_id == "s1"
    assert score.completeness == 1.0
    assert score.validity == 1.0
    assert score.uniqueness == 1.0
    assert score.consistency == 1.0
    assert score.freshness == 1.0
    assert score.overall == pytest.approx(1.0)
    assert score.passed is True
    assert score.issues == []


def test_score_session_formatted_without_source(frozen_time):
    score = DQ.score_session({
        "time_created": _NOW,
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
    })
    assert score.completeness == 1.0
    assert score.validity == 1.0
    assert score.consistency == 1.0  # source check skipped when absent
    assert score.overall == pytest.approx(1.0)
    assert score.passed is True
    assert score.issues == []


def test_score_session_missing_required_field(frozen_time):
    score = DQ.score_session({"session_id": "s1", "source": "opencode", "time_created": _NOW})
    assert score.completeness == 0.0
    assert "missing_fields:messages" in score.issues
    assert "no_messages" in score.issues
    assert score.passed is False


def test_score_session_malformed_raw_message(frozen_time):
    session = raw_session(messages=[
        {"role": "user", "parts": [{"type": "text", "text": "hi"}]},
        {"role": "assistant"},  # neither parts nor content
    ])
    score = DQ.score_session(session)
    assert "malformed_message" in score.issues
    assert score.validity < 1.0


def test_score_session_non_dict_message(frozen_time):
    session = raw_session(messages=[
        "not a dict",
        {"role": "assistant", "parts": [{"type": "text", "text": "hello"}]},
    ])
    score = DQ.score_session(session)
    assert "malformed_message" in score.issues


def test_score_session_unknown_source(frozen_time):
    score = DQ.score_session(raw_session(source="mystery"))
    assert "unknown_source:mystery" in score.issues
    assert score.consistency == pytest.approx(0.5)


def test_score_session_single_role(frozen_time):
    session = raw_session(messages=[
        {"role": "user", "parts": [{"type": "text", "text": "hi"}]},
        {"role": "user", "parts": [{"type": "text", "text": "again"}]},
    ])
    assert "single_role_conversation" in DQ.score_session(session).issues


@pytest.mark.parametrize("count", [0, 1])
def test_score_session_message_count_below_min(frozen_time, count):
    msgs = [
        {"role": "user", "parts": [{"type": "text", "text": "hi"}]}
        for _ in range(count)
    ]
    score = DQ.score_session(raw_session(messages=msgs))
    assert f"message_count_out_of_range:{count}" in score.issues


def test_score_session_message_count_above_max(frozen_time):
    count = DQ.MAX_MESSAGE_COUNT + 1
    msgs = [
        {"role": "user" if i % 2 == 0 else "assistant",
         "parts": [{"type": "text", "text": "x"}]}
        for i in range(count)
    ]
    score = DQ.score_session(raw_session(messages=msgs))
    assert f"message_count_out_of_range:{count}" in score.issues


def test_score_session_empty_parts_lower_validity(frozen_time):
    session = raw_session(messages=[
        {"role": "user", "parts": []},
        {"role": "assistant", "parts": [{"type": "text", "text": "hello"}]},
    ])
    assert DQ.score_session(session).validity == pytest.approx(4 / 5)


def test_score_session_empty_formatted_content_lower_validity(frozen_time):
    session = {
        "time_created": _NOW,
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": ""},
        ],
    }
    assert DQ.score_session(session).validity == pytest.approx(4 / 5)


@pytest.mark.parametrize("age_days, expected", [
    (0, 1.0),
    (89, 1.0),
    (90, 0.7),
    (364, 0.7),
    (365, 0.3),
    (1000, 0.3),
])
def test_score_session_freshness_bands(frozen_time, age_days, expected):
    session = raw_session(time_created=_NOW - age_days * _DAY)
    assert DQ.score_session(session).freshness == expected


@pytest.mark.parametrize("time_created", [0, -1, "recent", None])
def test_score_session_unknown_freshness(frozen_time, time_created):
    session = raw_session(time_created=time_created)
    assert DQ.score_session(session).freshness == 0.5


def test_score_session_does_not_mutate_input(frozen_time):
    session = raw_session()
    before = copy.deepcopy(session)
    DQ.score_session(session)
    assert session == before


# --- assess_batch ----------------------------------------------------------


def test_assess_batch_empty(frozen_time):
    report = DQ.assess_batch([])
    assert report.total == 0
    assert report.passed == 0
    assert report.failed == 0
    assert report.avg_score == 0.0
    assert report.min_score == 0.0
    assert report.issues_summary == {}
    assert report.timestamp == _NOW


def test_assess_batch_counts_and_scores(frozen_time):
    report = DQ.assess_batch([
        raw_session(session_id="good"),
        raw_session(session_id="bad", messages=[]),
    ])
    assert report.total == 2
    assert report.passed == 1
    assert report.failed == 1
    assert report.min_score < report.avg_score
    assert report.issues_summary["no_messages"] == 1


def test_assess_batch_groups_issues_by_prefix(frozen_time):
    report = DQ.assess_batch([
        raw_session(session_id="a", source="weird"),
        raw_session(session_id="b", source="other"),
    ])
    assert report.issues_summary["unknown_source"] == 2


def test_assess_batch_distinct_content_is_not_duplicate(frozen_time):
    other = raw_session(session_id="b", messages=[
        {"role": "user", "parts": [{"type": "text", "text": "different"}]},
        {"role": "assistant", "parts": [{"type": "text", "text": "reply"}]},
    ])
    report = DQ.assess_batch([raw_session(session_id="a"), other])
    assert "duplicate" not in report.issues_summary
    assert report.passed == 2


def test_assess_batch_duplicate_on_strong_session_still_passes(frozen_time):
    report = DQ.assess_batch([
        raw_session(session_id="a"),
        raw_session(session_id="b"),
    ])
    assert report.issues_summary["duplicate"] == 1
    assert report.passed == 2  # 1.0 * 0.9 is still above the gate


def test_assess_batch_duplicate_penalty_can_fail(frozen_time):
    report = DQ.assess_batch([marginal_session("a"), marginal_session("b")])
    assert report.issues_summary["duplicate"] == 1
    assert report.passed == 1
    assert report.failed == 1


# --- filter_quality --------------------------------------------------------


def test_filter_quality_default_threshold(frozen_time):
    good = raw_session(session_id="good")
    bad = raw_session(session_id="bad", messages=[])
    assert DQ.filter_quality([good, bad]) == [good]


def test_filter_quality_returns_original_objects(frozen_time):
    good = raw_session()
    assert DQ.filter_quality([good])[0] is good


def test_filter_quality_respects_custom_threshold(frozen_time):
    good = raw_session()
    assert DQ.filter_quality([good], min_score=1.1) == []


def test_filter_quality_requires_passed_flag_even_when_overall_qualifies(frozen_time):
    weak = raw_session(session_id="weak", messages=[])
    score = DQ.score_session(weak)
    assert score.overall >= 0.3
    assert score.passed is False
    # The overall meets the custom floor, but the gate flag vetoes it.
    assert DQ.filter_quality([weak], min_score=score.overall) == []
