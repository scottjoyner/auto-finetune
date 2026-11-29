"""Pure helpers shared by the notification and metrics subsystems.

There is deliberately no I/O in this module: no network, no filesystem, no
subprocesses and no clock reads. Every value is a deterministic function of its
arguments, so these helpers can be exercised hermetically and reused from both
``src.notify`` and ``src.metrics`` without dragging either module's side effects
into the tests.

The helpers were extracted from ``notify.py`` and ``metrics.py`` so the two
subsystems agree on one definition of an event's severity and of a metric's
improvement direction. Both modules re-export the names they used to define
locally, so existing callers keep working.
"""
from __future__ import annotations

import json
from typing import Any

# Event severity mapping. A new ``*_failed`` event that is not registered here
# would render as "info" and hide a real failure from the operator.
EVENT_SEVERITY: dict[str, str] = {
    "training_complete": "info",
    "training_started": "info",
    "training_failed": "error",
    "deploy_complete": "info",
    "deploy_failed": "error",
    "rollback_complete": "info",
    "rollback_failed": "error",
    "harvest_complete": "info",
    "harvest_failed": "error",
    "eval_complete": "info",
    "error": "error",
}

# Explicit, not a substring test on the metric name. "loss" in metric
# misclassified eval_perplexity as higher-is-better, so get_best returned the
# *worst* model and detect_regression reported a 25x perplexity blow-up as
# "latest is best". Lower is better for all of these.
LOWER_IS_BETTER: frozenset[str] = frozenset({
    "train_loss", "train_loss_final", "eval_loss", "eval_perplexity",
    "train_runtime_seconds",
})


# --- notification helpers --------------------------------------------------

def severity_for_event(event: str) -> str:
    """Return the registered severity for ``event``, defaulting to "info"."""
    return EVENT_SEVERITY.get(event, "info")


def is_known_event(event: str) -> bool:
    """Whether ``event`` is registered (an unknown event is a likely typo)."""
    return event in EVENT_SEVERITY


def build_webhook_payload(notification: Any) -> bytes:
    """Serialize a notification into the JSON body sent to webhooks.

    Pure: the caller owns the network. Keeping serialization here means the
    wire format can be tested without a socket or a clock.
    """
    return json.dumps({
        "text": (f"[{notification.severity.upper()}] "
                 f"{notification.event}: {notification.message}"),
        "event": notification.event,
        "severity": notification.severity,
        "timestamp": notification.timestamp,
        "data": notification.data,
    }).encode()


def build_notification_record(notification: Any) -> dict:
    """Build the JSON-serializable dict appended to the notification log."""
    return {
        "event": notification.event,
        "message": notification.message,
        "timestamp": notification.timestamp,
        "severity": notification.severity,
        "data": notification.data,
    }


# --- metrics helpers -------------------------------------------------------

def metric_direction(metric: str) -> str:
    """Return "lower" or "higher" -- which way is an improvement."""
    return "lower" if metric in LOWER_IS_BETTER else "higher"


def regression_direction(metric: str) -> str:
    """Direction word for a regression of ``metric`` in the report message."""
    return "higher" if metric_direction(metric) == "lower" else "lower"


def is_regression(
    value: float,
    best: float,
    metric: str,
    threshold: float = 0.05,
) -> bool:
    """Whether ``value`` is worse than ``best`` by more than ``threshold``.

    The comparison honours ``metric_direction``; the caller is responsible for
    checking that both values are present. Zero and negative baselines are
    handled as plain arithmetic (no division here).
    """
    if metric_direction(metric) == "lower":
        return value > best * (1 + threshold)
    return value < best * (1 - threshold)


def compare_metric_values(v1: float, v2: float) -> dict:
    """Return the delta and rounded percentage change between two values."""
    delta = v2 - v1
    pct = (delta / abs(v1) * 100) if v1 != 0 else 0
    return {"delta": delta, "pct_change": round(pct, 2)}


def build_summary(count: int, labels: list[str], losses: list[float],
                  tools: list[float]) -> dict:
    """Aggregate already-collected metric values into a summary dict."""
    return {
        "count": count,
        "labels": list(set(labels)),
        "avg_eval_loss": sum(losses) / len(losses) if losses else None,
        "best_eval_loss": min(losses) if losses else None,
        "avg_tool_exact": sum(tools) / len(tools) if tools else None,
        "best_tool_exact": max(tools) if tools else None,
    }
