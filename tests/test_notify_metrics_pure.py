"""Hermetic tests for the pure helpers in ``src.notify_metrics``.

Everything exercised here is a deterministic function of its arguments: no
network, no filesystem, no subprocesses and no clock reads. A dedicated test
makes those I/O entry points raise to prove the helpers never reach for them.

The helpers were lifted out of ``src.notify`` and ``src.metrics``; the tests in
``test_notify.py`` / ``test_metrics.py`` cover the impure callers that do the
actual I/O, while this file pins the shared decisions (severity lookup, metric
direction, regression arithmetic, wire/log serialization).
"""
from __future__ import annotations

import builtins
import json
import socket
import subprocess
import time
from dataclasses import dataclass

import pytest

from src import notify_metrics as nm


@dataclass
class FakeNotification:
    """Minimal notification stand-in; no dependency on the impure module."""
    event: str
    message: str
    timestamp: float
    severity: str
    data: dict | None = None


def _notice(**kw):
    defaults = dict(event="training_failed", message="boom", timestamp=1000.0,
                    severity="error", data=None)
    defaults.update(kw)
    return FakeNotification(**defaults)


# --- severity lookup -------------------------------------------------------

@pytest.mark.parametrize("event,severity", sorted(nm.EVENT_SEVERITY.items()))
def test_severity_for_event_matches_table(event, severity):
    assert nm.severity_for_event(event) == severity


@pytest.mark.parametrize("event", ["", "training_faild", "TYPHOON", "new_event"])
def test_unknown_event_defaults_to_info(event):
    # Non-escalating on purpose: alert fatigue would hide real errors.
    assert nm.severity_for_event(event) == "info"
    assert nm.is_known_event(event) is False


@pytest.mark.parametrize("event", sorted(nm.EVENT_SEVERITY))
def test_known_event_is_known(event):
    assert nm.is_known_event(event) is True


def test_every_registered_failure_is_an_error():
    # A new *_failed event nobody registered would render as info.
    failures = [e for e in nm.EVENT_SEVERITY if e.endswith("_failed")]
    assert failures
    assert all(nm.EVENT_SEVERITY[e] == "error" for e in failures)


def test_severity_table_values_are_valid():
    assert set(nm.EVENT_SEVERITY.values()) <= {"info", "warning", "error"}


# --- metric direction ------------------------------------------------------

@pytest.mark.parametrize("metric", sorted(nm.LOWER_IS_BETTER))
def test_lower_is_better_set(metric):
    assert nm.metric_direction(metric) == "lower"


def test_perplexity_is_explicitly_lower_is_better():
    # Regression: a `"loss" in metric` substring test classified perplexity
    # as higher-is-better and reported a 25x blow-up as "latest is best".
    assert nm.metric_direction("eval_perplexity") == "lower"
    assert nm.metric_direction("train_loss_final") == "lower"


@pytest.mark.parametrize("metric", [
    "tool_exact_match", "tool_partial_match", "tool_recall", "dataset_size",
    "train_samples_per_second", "accuracy",
])
def test_higher_is_better_metrics(metric):
    assert nm.metric_direction(metric) == "higher"


def test_unknown_metric_defaults_to_higher():
    # Never raise on a metric name the table has not seen.
    assert nm.metric_direction("brand_new_metric") == "higher"


@pytest.mark.parametrize("metric,word", [
    ("eval_loss", "higher"),
    ("eval_perplexity", "higher"),
    ("tool_exact_match", "lower"),
    ("unknown", "lower"),
])
def test_regression_direction(metric, word):
    assert nm.regression_direction(metric) == word


# --- webhook serialization -------------------------------------------------

def test_webhook_payload_roundtrips_exactly():
    n = _notice(data={"loss": 0.5})
    payload = nm.build_webhook_payload(n)
    assert isinstance(payload, bytes)
    assert json.loads(payload) == {
        "text": "[ERROR] training_failed: boom",
        "event": "training_failed",
        "severity": "error",
        "timestamp": 1000.0,
        "data": {"loss": 0.5},
    }


@pytest.mark.parametrize("severity", ["info", "warning", "error"])
def test_webhook_payload_text_uses_uppercase_severity(severity):
    payload = json.loads(nm.build_webhook_payload(_notice(severity=severity)))
    assert payload["text"].startswith(f"[{severity.upper()}] ")


def test_webhook_payload_is_deterministic():
    n = _notice(data={"k": [1, 2, 3]})
    assert nm.build_webhook_payload(n) == nm.build_webhook_payload(n)


def test_webhook_payload_preserves_none_data():
    assert json.loads(nm.build_webhook_payload(_notice()))["data"] is None


def test_webhook_payload_handles_unicode():
    payload = nm.build_webhook_payload(_notice(message="训练失败: 💥"))
    assert "训练失败: 💥" in json.loads(payload)["text"]


# --- log record serialization ----------------------------------------------

def test_notification_record_is_exact():
    n = _notice(event="deploy_failed", message="node2 unreachable",
                timestamp=42.5, severity="error", data={"node": "node2"})
    assert nm.build_notification_record(n) == {
        "event": "deploy_failed",
        "message": "node2 unreachable",
        "timestamp": 42.5,
        "severity": "error",
        "data": {"node": "node2"},
    }


def test_notification_record_does_not_mutate_notification():
    data = {"loss": 0.5}
    n = _notice(data=data)
    before = json.dumps(n.data, sort_keys=True)
    nm.build_notification_record(n)
    assert json.dumps(n.data, sort_keys=True) == before


def test_notification_record_is_json_serializable():
    record = nm.build_notification_record(_notice(data={"nested": {"x": 1}}))
    assert json.loads(json.dumps(record)) == record


# --- regression arithmetic -------------------------------------------------

@pytest.mark.parametrize("value,best,metric,expected", [
    (0.9, 0.5, "eval_loss", True),      # 80% worse
    (0.51, 0.5, "eval_loss", False),    # 2% worse, under 5%
    (0.525, 0.5, "eval_loss", False),   # exactly at threshold: not a regression
    (0.526, 0.5, "eval_loss", True),
    (0.4, 0.5, "eval_loss", False),     # improved
    (50.0, 2.0, "eval_perplexity", True),  # the 25x blow-up case
    (2.1, 2.0, "eval_perplexity", False),
])
def test_lower_is_better_regression(value, best, metric, expected):
    assert nm.is_regression(value, best, metric, threshold=0.05) is expected


@pytest.mark.parametrize("value,best,expected", [
    (0.4, 0.9, True),     # tool match dropped a lot
    (0.86, 0.9, False),   # 4.4% drop, under 5%
    (0.855, 0.9, False),  # exactly at threshold
    (0.85, 0.9, True),
    (0.95, 0.9, False),   # improved
])
def test_higher_is_better_regression(value, best, expected):
    assert nm.is_regression(value, best, "tool_exact_match", 0.05) is expected


def test_custom_threshold():
    assert nm.is_regression(0.7, 0.5, "eval_loss", 0.5) is False
    assert nm.is_regression(0.8, 0.5, "eval_loss", 0.5) is True


@pytest.mark.parametrize("value,best,metric,expected", [
    (0.0, 0.0, "eval_loss", False),
    (0.1, 0.0, "eval_loss", True),
    (-0.1, 0.0, "tool_exact_match", True),
    (0.0, 0.0, "tool_exact_match", False),
])
def test_zero_baseline_is_plain_arithmetic(value, best, metric, expected):
    # No division by the baseline here, so zero is safe.
    assert nm.is_regression(value, best, metric) is expected


# --- version comparison arithmetic -----------------------------------------

@pytest.mark.parametrize("v1,v2,delta,pct", [
    (1.0, 0.5, -0.5, -50.0),
    (0.5, 1.0, 0.5, 100.0),
    (0.0, 0.5, 0.5, 0),
    (0.8, 0.4, -0.4, -50.0),
])
def test_compare_metric_values(v1, v2, delta, pct):
    result = nm.compare_metric_values(v1, v2)
    assert result["delta"] == pytest.approx(delta)
    assert result["pct_change"] == pytest.approx(pct)


def test_compare_metric_values_rounds_percentage():
    result = nm.compare_metric_values(3.0, 4.0)
    assert result["pct_change"] == 33.33


# --- summary aggregation ---------------------------------------------------

def test_build_summary_empty():
    assert nm.build_summary(0, [], [], []) == {
        "count": 0,
        "labels": [],
        "avg_eval_loss": None,
        "best_eval_loss": None,
        "avg_tool_exact": None,
        "best_tool_exact": None,
    }


def test_build_summary_aggregates():
    out = nm.build_summary(
        2, ["L", "L", "other"], [0.4, 0.2], [0.5, 0.9],
    )
    assert out["count"] == 2
    assert set(out["labels"]) == {"L", "other"}
    assert out["avg_eval_loss"] == pytest.approx(0.3)
    assert out["best_eval_loss"] == pytest.approx(0.2)
    assert out["avg_tool_exact"] == pytest.approx(0.7)
    assert out["best_tool_exact"] == pytest.approx(0.9)


def test_build_summary_handles_partial_data():
    out = nm.build_summary(1, ["L"], [], [0.8])
    assert out["avg_eval_loss"] is None
    assert out["best_eval_loss"] is None
    assert out["avg_tool_exact"] == pytest.approx(0.8)


# --- hermeticity -----------------------------------------------------------

def test_helpers_never_touch_io(monkeypatch):
    """Every helper must work with all I/O entry points disabled."""
    def forbidden(*a, **k):
        raise AssertionError("pure helper attempted I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(time, "time", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)

    n = _notice(data={"k": 1})
    assert nm.severity_for_event("training_failed") == "error"
    assert nm.is_known_event("training_failed") is True
    assert nm.metric_direction("eval_loss") == "lower"
    assert nm.regression_direction("eval_loss") == "higher"
    assert nm.is_regression(0.9, 0.5, "eval_loss") is True
    assert nm.compare_metric_values(1.0, 0.5)["delta"] == pytest.approx(-0.5)
    assert nm.build_summary(1, ["L"], [0.5], [])["count"] == 1
    assert json.loads(nm.build_webhook_payload(n))["event"] == "training_failed"
    assert nm.build_notification_record(n)["event"] == "training_failed"
