"""Hermetic tests for the pure helpers in ``src.metrics``.

No filesystem, network, subprocess or clock reads happen here. The
``MetricsTracker`` instances are built with ``__new__`` and populated directly,
so even the ``_load()`` ``stat`` in ``__init__`` and the ``_save()`` in
``record()`` are bypassed; only read-only decision/arithmetic methods run.

``tests/test_metrics.py`` covers the impure callers (record/persistence,
corrupt history, CLI). This file pins the *pure* decisions: which way a metric
moves, how best/latest/history are selected, regression threshold arithmetic,
and the comparison/summary output shapes. A final test replaces all four I/O
entry points with bombs and calls every helper to prove none of them reaches
for the outside world.
"""
from __future__ import annotations

import builtins
import os
import socket
import subprocess
import time
from dataclasses import asdict

import pytest

from src.metrics import (
    LOWER_IS_BETTER,
    MetricsTracker,
    TrainingMetrics,
    metric_direction,
)


def _entry(model_id, *, label="L", version=1, ts=1.0, **kw):
    return TrainingMetrics(
        model_id=model_id, label=label, version=version, timestamp=ts, **kw
    )


def _tracker(*entries):
    """A tracker with no backing file -- pure in-memory metrics only."""
    t = MetricsTracker.__new__(MetricsTracker)
    t.metrics_path = "/nonexistent/training-metrics.json"
    t.metrics = list(entries)
    return t


# --- direction table -------------------------------------------------------

EXPECTED_LOWER = frozenset({
    "train_loss", "train_loss_final", "eval_loss", "eval_perplexity",
    "train_runtime_seconds",
})


def test_lower_is_better_table_is_exact_and_immutable():
    # An explicit table, not a substring test on the metric name.
    assert LOWER_IS_BETTER == EXPECTED_LOWER
    assert isinstance(LOWER_IS_BETTER, frozenset)


@pytest.mark.parametrize("metric", sorted(EXPECTED_LOWER))
def test_table_metrics_are_lower_is_better(metric):
    assert metric_direction(metric) == "lower"


@pytest.mark.parametrize("metric", [
    "eval_perplexity", "train_loss_final", "train_runtime_seconds",
])
def test_confusable_names_are_still_lower(metric):
    # Regression: `"loss" in metric` misread perplexity as higher-is-better,
    # so get_best returned the worst model and a 25x blow-up looked like a win.
    assert metric_direction(metric) == "lower"


@pytest.mark.parametrize("metric", [
    "tool_exact_match", "tool_partial_match", "tool_recall", "dataset_size",
    "train_samples_per_second", "accuracy", "lossy_metric", "", None,
])
def test_everything_else_defaults_to_higher(metric):
    # "lossy_metric" contains 'loss' but is not in the table: never guess.
    assert metric_direction(metric) == "higher"


def test_direction_is_deterministic():
    for metric in ("eval_loss", "eval_perplexity", "tool_exact_match", "new"):
        assert metric_direction(metric) == metric_direction(metric)


# --- get_best --------------------------------------------------------------

def test_get_best_lower_picks_minimum():
    t = _tracker(
        _entry("a", version=1, eval_loss=0.9),
        _entry("b", version=2, eval_loss=0.3),
        _entry("c", version=3, eval_loss=0.7),
    )
    assert t.get_best("L", "eval_loss").model_id == "b"


def test_get_best_higher_picks_maximum():
    t = _tracker(
        _entry("a", version=1, tool_exact_match=0.4),
        _entry("b", version=2, tool_exact_match=0.8),
        _entry("c", version=3, tool_exact_match=0.6),
    )
    assert t.get_best("L", "tool_exact_match").model_id == "b"


def test_get_best_unknown_metric_uses_higher_default():
    t = _tracker(
        _entry("low", version=1, dataset_size=10),
        _entry("high", version=2, dataset_size=99),
    )
    assert t.get_best("L", "unknown_metric") is None  # no entry carries the field
    assert t.get_best("L", "dataset_size").model_id == "high"


def test_get_best_ignores_none_values():
    t = _tracker(
        _entry("none", version=1, eval_loss=None),
        _entry("real", version=2, eval_loss=0.5),
    )
    best = t.get_best("L", "eval_loss")
    assert best is not None and best.model_id == "real"


def test_get_best_all_none_is_none():
    t = _tracker(_entry("a", eval_loss=None), _entry("b", eval_loss=None))
    assert t.get_best("L", "eval_loss") is None


def test_get_best_empty_or_unknown_label_is_none():
    t = _tracker(_entry("a", label="A", eval_loss=0.1))
    assert t.get_best("missing", "eval_loss") is None
    assert _tracker().get_best("L") is None


def test_get_best_is_scoped_to_label():
    t = _tracker(
        _entry("good", label="A", version=1, eval_loss=0.1),
        _entry("bad", label="B", version=2, eval_loss=9.9),
    )
    assert t.get_best("A", "eval_loss").model_id == "good"
    assert t.get_best("B", "eval_loss").model_id == "bad"


def test_get_best_tie_keeps_first_inserted():
    t = _tracker(
        _entry("first", version=1, eval_loss=0.5),
        _entry("second", version=2, eval_loss=0.5),
    )
    # min() is stable: equal values resolve to the first candidate.
    assert t.get_best("L", "eval_loss").model_id == "first"


# --- detect_regression -----------------------------------------------------

def test_lower_is_better_regression_and_message():
    t = _tracker(
        _entry("good", version=1, ts=1.0, eval_loss=0.5),
        _entry("bad", version=2, ts=2.0, eval_loss=0.9),
    )
    regressed, msg = t.detect_regression("L", threshold=0.05, metric="eval_loss")
    assert regressed is True
    assert msg == (
        "regression detected: eval_loss=0.9000 "
        "(best was 0.5000, higher than threshold)"
    )


def test_higher_is_better_regression_and_message():
    t = _tracker(
        _entry("good", version=1, ts=1.0, tool_exact_match=0.9),
        _entry("bad", version=2, ts=2.0, tool_exact_match=0.4),
    )
    regressed, msg = t.detect_regression("L", metric="tool_exact_match")
    assert regressed is True
    assert msg == (
        "regression detected: tool_exact_match=0.4000 "
        "(best was 0.9000, lower than threshold)"
    )


def test_perplexity_blowup_is_a_regression():
    t = _tracker(
        _entry("good", version=1, ts=1.0, eval_perplexity=2.0),
        _entry("bad", version=2, ts=2.0, eval_perplexity=50.0),
    )
    regressed, msg = t.detect_regression("L", metric="eval_perplexity")
    assert regressed is True
    assert "eval_perplexity=50.0000" in msg
    assert "higher than threshold" in msg


@pytest.mark.parametrize("value,expected", [
    (0.51, False),   # 2% worse, under the threshold
    (0.525, False),  # exactly 5% worse: strict `>` means no regression
    (0.526, True),
    (0.4, False),    # improved
])
def test_lower_threshold_boundary(value, expected):
    t = _tracker(
        _entry("best", version=1, ts=1.0, eval_loss=0.5),
        _entry("latest", version=2, ts=2.0, eval_loss=value),
    )
    assert t.detect_regression("L", 0.05, "eval_loss")[0] is expected


@pytest.mark.parametrize("value,expected", [
    (0.86, False),   # 4.4% worse, under the threshold
    (0.855, False),  # exactly 5% worse: strict `<` means no regression
    (0.854, True),
    (0.95, False),   # improved
])
def test_higher_threshold_boundary(value, expected):
    t = _tracker(
        _entry("best", version=1, ts=1.0, tool_exact_match=0.9),
        _entry("latest", version=2, ts=2.0, tool_exact_match=value),
    )
    assert t.detect_regression("L", 0.05, "tool_exact_match")[0] is expected


def test_custom_threshold():
    t = _tracker(
        _entry("best", version=1, ts=1.0, eval_loss=0.5),
        _entry("latest", version=2, ts=2.0, eval_loss=0.8),
    )
    # 0.8 vs 0.5 is exactly 60% worse: strict `>` makes threshold 0.6 a pass.
    assert t.detect_regression("L", 0.6, "eval_loss")[0] is False
    assert t.detect_regression("L", 0.5, "eval_loss")[0] is True


def test_zero_and_negative_baselines_are_plain_arithmetic():
    # No division by the baseline here, so zero/negative values cannot blow up.
    cases = [
        (0.0, 0.0, "eval_loss", False),
        (0.1, 0.0, "eval_loss", True),
        (-1.1, -1.0, "eval_loss", False),  # -1.1 > -1.05 is false
        (-0.9, -1.0, "eval_loss", True),   # -0.9 > -1.05 is true
        (0.0, 0.0, "tool_exact_match", False),
        (-0.1, 0.0, "tool_exact_match", True),
    ]
    for value, best, metric, expected in cases:
        t = _tracker(
            _entry("best", version=1, ts=1.0, **{metric: best}),
            _entry("latest", version=2, ts=2.0, **{metric: value}),
        )
        assert t.detect_regression("L", 0.05, metric)[0] is expected, (value, best, metric)


def test_ok_message_shape():
    t = _tracker(
        _entry("best", version=1, ts=1.0, eval_loss=0.5),
        _entry("latest", version=2, ts=2.0, eval_loss=0.51),
    )
    assert t.detect_regression("L", metric="eval_loss") == (
        False, "OK: eval_loss=0.5100 (best=0.5000)"
    )


def test_latest_is_best_short_circuits_even_if_values_look_bad():
    # Same model_id means "no decision change", regardless of the arithmetic.
    t = _tracker(
        _entry("same", version=1, ts=1.0, eval_loss=0.9),
        _entry("same", version=2, ts=2.0, eval_loss=0.5),
    )
    assert t.detect_regression("L", metric="eval_loss") == (False, "latest is best")


def test_insufficient_data_paths():
    assert _tracker().detect_regression("L") == (False, "insufficient data")
    t = _tracker(_entry("a", eval_loss=None))
    assert t.detect_regression("L") == (False, "insufficient data")


def test_metric_not_available_on_latest():
    t = _tracker(
        _entry("best", version=1, ts=1.0, eval_loss=0.5),
        _entry("latest", version=2, ts=2.0),
    )
    assert t.detect_regression("L", metric="eval_loss") == (
        False, "metric not available"
    )


def test_regression_is_scoped_to_label():
    t = _tracker(
        _entry("a-good", label="A", version=1, ts=1.0, eval_loss=0.1),
        _entry("b-bad", label="B", version=2, ts=2.0, eval_loss=9.9),
    )
    assert t.detect_regression("A")[0] is False
    assert t.detect_regression("B")[0] is False  # only one B candidate -> best is latest


# --- history / latest ------------------------------------------------------

def test_get_history_newest_first_with_limit():
    t = _tracker(*(
        _entry(f"m{i}", version=i, ts=100.0 + i, eval_loss=1.0)
        for i in range(10)
    ))
    assert [m.version for m in t.get_history("L", limit=5)] == [9, 8, 7, 6, 5]


def test_get_history_label_none_returns_all():
    t = _tracker(
        _entry("a", label="A", version=1, ts=1.0),
        _entry("b", label="B", version=2, ts=2.0),
    )
    assert [m.model_id for m in t.get_history()] == ["b", "a"]


def test_get_history_limit_zero_and_exceeding_count():
    t = _tracker(
        _entry("a", version=1, ts=1.0),
        _entry("b", version=2, ts=2.0),
    )
    assert t.get_history("L", limit=0) == []
    assert len(t.get_history("L", limit=50)) == 2


def test_get_history_equal_timestamps_keep_insertion_order():
    t = _tracker(
        _entry("first", version=1, ts=5.0),
        _entry("second", version=2, ts=5.0),
    )
    assert [m.model_id for m in t.get_history("L")] == ["first", "second"]


def test_get_latest_max_timestamp_and_tie_behavior():
    t = _tracker(
        _entry("old", version=1, ts=1.0),
        _entry("new", version=2, ts=2.0),
        _entry("other", label="B", version=3, ts=3.0),
    )
    assert t.get_latest("L").model_id == "new"
    assert t.get_latest("B").model_id == "other"
    assert t.get_latest("missing") is None
    tie = _tracker(_entry("first", ts=5.0), _entry("second", ts=5.0))
    assert tie.get_latest("L").model_id == "first"


# --- compare_versions ------------------------------------------------------

def test_compare_defaults_to_latest_two_by_version():
    t = _tracker(
        _entry("v1", version=2, ts=1.0, eval_loss=0.8),
        _entry("v2", version=1, ts=2.0, eval_loss=0.4),
    )
    out = t.compare_versions("L")
    # Sorting is by `version`, not by timestamp or insertion order: v2 holds
    # the lower version and the lower loss, so the delta is positive.
    assert (out["v1"], out["v2"]) == ("v2", "v1")
    assert out["metrics"]["eval_loss"]["delta"] == pytest.approx(0.4)


def test_compare_explicit_versions_respect_argument_order():
    t = _tracker(
        _entry("v1", version=1, eval_loss=0.8),
        _entry("v2", version=2, eval_loss=0.4),
        _entry("v3", version=3, eval_loss=0.2),
    )
    out = t.compare_versions("L", v1=3, v2=1)
    assert (out["v1"], out["v2"]) == ("v3", "v1")
    assert out["metrics"]["eval_loss"]["delta"] == pytest.approx(0.6)


@pytest.mark.parametrize("v1,v2,delta,pct", [
    (1.0, 0.5, -0.5, -50.0),
    (0.5, 1.0, 0.5, 100.0),
    (0.0, 0.5, 0.5, 0),
    (-2.0, -1.0, 1.0, 50.0),  # percentage uses abs(v1)
    (3.0, 4.0, 1.0, 33.33),   # rounded to two decimals
])
def test_compare_arithmetic(v1, v2, delta, pct):
    t = _tracker(
        _entry("a", version=1, tool_exact_match=v1),
        _entry("b", version=2, tool_exact_match=v2),
    )
    cell = t.compare_versions("L")["metrics"]["tool_exact_match"]
    assert cell["delta"] == pytest.approx(delta)
    assert cell["pct_change"] == pytest.approx(pct)
    assert cell["v1"] == v1 and cell["v2"] == v2


def test_compare_same_version_has_zero_delta():
    t = _tracker(
        _entry("a", version=1, eval_loss=0.5),
        _entry("b", version=2, eval_loss=0.4),
    )
    out = t.compare_versions("L", v1=1, v2=1)
    assert out["metrics"]["eval_loss"]["delta"] == 0
    assert out["metrics"]["eval_loss"]["pct_change"] == 0


def test_compare_skips_metrics_missing_on_either_side():
    t = _tracker(
        _entry("a", version=1, eval_loss=0.8, tool_partial_match=0.5),
        _entry("b", version=2, eval_loss=0.4, tool_exact_match=0.5),
    )
    metrics = t.compare_versions("L")["metrics"]
    assert "eval_loss" in metrics
    assert "tool_exact_match" not in metrics
    assert "tool_partial_match" not in metrics
    # Only the five explicitly listed fields are compared.
    assert set(metrics) == {"eval_loss"}


def test_compare_error_shapes():
    t = _tracker(_entry("a", version=1, eval_loss=0.8))
    assert t.compare_versions("L") == {"error": "need at least 2 versions to compare"}
    assert t.compare_versions("missing") == {"error": "need at least 2 versions to compare"}
    two = _tracker(
        _entry("a", version=1, eval_loss=0.8),
        _entry("b", version=2, eval_loss=0.4),
    )
    assert two.compare_versions("L", v1=1, v2=99)["error"] == "version not found"
    assert two.compare_versions("L", v1=99, v2=1)["error"] == "version not found"


# --- summary ---------------------------------------------------------------

def test_summary_empty_is_exactly_count_only():
    assert _tracker().summary("L") == {"count": 0}
    assert _tracker(_entry("a", label="A")).summary("missing") == {"count": 0}


def test_summary_aggregates_and_deduplicates_labels():
    t = _tracker(
        _entry("a", label="L", eval_loss=0.4, tool_exact_match=0.5),
        _entry("b", label="L", eval_loss=0.2, tool_exact_match=0.9),
        _entry("c", label="other", eval_loss=None, tool_exact_match=None),
    )
    out = t.summary("L")
    assert out["count"] == 2
    assert out["labels"] == ["L"]
    assert out["avg_eval_loss"] == pytest.approx(0.3)
    assert out["best_eval_loss"] == pytest.approx(0.2)
    assert out["avg_tool_exact"] == pytest.approx(0.7)
    assert out["best_tool_exact"] == pytest.approx(0.9)
    all_labels = t.summary()
    assert all_labels["count"] == 3
    assert set(all_labels["labels"]) == {"L", "other"}


def test_summary_with_partial_data():
    t = _tracker(_entry("a", eval_loss=None, tool_exact_match=0.8))
    out = t.summary("L")
    assert out["avg_eval_loss"] is None
    assert out["best_eval_loss"] is None
    assert out["avg_tool_exact"] == pytest.approx(0.8)
    assert out["best_tool_exact"] == pytest.approx(0.8)


# --- TrainingMetrics data container ---------------------------------------

def test_entry_optional_fields_default_to_none():
    m = _entry("m")
    for field in (
        "train_loss", "train_loss_final", "train_runtime_seconds",
        "train_samples_per_second", "eval_loss", "eval_perplexity",
        "tool_exact_match", "tool_partial_match", "tool_recall",
        "dataset_size", "dataset_label", "gpu_name", "gpu_memory_gb",
    ):
        assert getattr(m, field) is None, field


def test_entry_asdict_roundtrips_purely():
    m = _entry("m", label="L", version=3, ts=1.5, eval_loss=0.4)
    data = asdict(m)
    assert data["model_id"] == "m" and data["timestamp"] == 1.5
    assert TrainingMetrics(**data) == m


# --- hermeticity -----------------------------------------------------------

def test_pure_helpers_never_touch_io(monkeypatch):
    """Every helper must work with all I/O entry points disabled."""
    def forbidden(*a, **k):
        raise AssertionError("pure metric helper reached for I/O")

    with monkeypatch.context() as m:
        for obj, name in (
            (builtins, "open"),
            (os.path, "exists"),
            (os, "makedirs"),
            (time, "time"),
            (socket, "socket"),
            (subprocess, "run"),
        ):
            m.setattr(obj, name, forbidden)

        t = _tracker(
            _entry("best", version=1, ts=1.0, eval_loss=0.5,
                   tool_exact_match=0.9),
            _entry("latest", version=2, ts=2.0, eval_loss=0.9,
                   tool_exact_match=0.4),
        )
        results = {
            "direction": metric_direction("eval_perplexity"),
            "best": t.get_best("L", "eval_loss").model_id,
            "history": [x.model_id for x in t.get_history("L", limit=1)],
            "latest": t.get_latest("L").model_id,
            "regression": t.detect_regression("L"),
            "comparison": t.compare_versions("L")["metrics"]["eval_loss"]["delta"],
            "summary": t.summary("L")["count"],
            "asdict": asdict(_entry("m"))["model_id"],
        }

    # Assertions run after monkeypatch restores, so failure reporting stays sane.
    assert results == {
        "direction": "lower",
        "best": "best",
        "history": ["latest"],
        "latest": "latest",
        "regression": (True,
                       "regression detected: eval_loss=0.9000 "
                       "(best was 0.5000, higher than threshold)"),
        "comparison": pytest.approx(0.4),
        "summary": 2,
        "asdict": "m",
    }
