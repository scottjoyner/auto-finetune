"""Hermetic tests for the pure helpers in src/alerting.py.

The state-only helpers (the Alert dataclass plus ``recent``, ``unacknowledged``
and ``summary``) are exercised without any filesystem, network, subprocess or
config I/O: AlertManager is built with ``object.__new__`` so ``__init__`` (and
its ``_load()`` disk read) never runs. Nothing here writes to the project root.
"""
from __future__ import annotations

from dataclasses import asdict

from src.alerting import Alert, AlertManager


def _alert(aid, level="info", source="test", message="msg", ts=0.0,
           metadata=None, acknowledged=False):
    return Alert(
        alert_id=aid,
        level=level,
        source=source,
        message=message,
        timestamp=ts,
        metadata=metadata if metadata is not None else {},
        acknowledged=acknowledged,
    )


def _manager(*alerts):
    """An AlertManager with no ``__init__`` -- hermetic, no disk I/O."""
    am = object.__new__(AlertManager)
    am.alerts = list(alerts)
    return am


# --- Alert dataclass -------------------------------------------------------

def test_alert_defaults_are_independent():
    first = Alert(alert_id="a", level="info", source="s", message="m", timestamp=1.0)
    second = Alert(alert_id="b", level="info", source="s", message="m", timestamp=2.0)
    assert first.metadata == {}
    assert first.acknowledged is False
    first.metadata["leak"] = True
    assert second.metadata == {}  # default_factory, not a shared mutable default


def test_alert_asdict_round_trip():
    alert = _alert("a", level="error", metadata={"code": 42}, acknowledged=True)
    assert asdict(alert) == {
        "alert_id": "a",
        "level": "error",
        "source": "test",
        "message": "msg",
        "timestamp": 0.0,
        "metadata": {"code": 42},
        "acknowledged": True,
    }
    assert Alert(**asdict(alert)) == alert


# --- recent() --------------------------------------------------------------

def test_recent_sorts_by_timestamp_descending():
    am = _manager(_alert("old", ts=1.0), _alert("new", ts=3.0), _alert("mid", ts=2.0))
    assert [a.alert_id for a in am.recent()] == ["new", "mid", "old"]


def test_recent_is_stable_for_equal_timestamps():
    am = _manager(_alert("first", ts=1.0), _alert("second", ts=1.0))
    assert [a.alert_id for a in am.recent()] == ["first", "second"]


def test_recent_filters_by_level():
    am = _manager(
        _alert("i1", level="info", ts=1.0),
        _alert("e1", level="error", ts=2.0),
        _alert("i2", level="info", ts=3.0),
    )
    assert [a.alert_id for a in am.recent(level="info")] == ["i2", "i1"]
    assert [a.alert_id for a in am.recent(level="error")] == ["e1"]
    assert am.recent(level="critical") == []


def test_recent_respects_limit():
    am = _manager(*[_alert(f"a{i}", ts=float(i)) for i in range(5)])
    assert [a.alert_id for a in am.recent(limit=2)] == ["a4", "a3"]
    assert am.recent(limit=0) == []


def test_recent_on_empty_store():
    assert _manager().recent() == []


def test_recent_does_not_mutate_store():
    alerts = [_alert("old", ts=1.0), _alert("new", ts=3.0)]
    am = _manager(*alerts)
    am.recent()
    assert am.alerts == alerts  # same objects, same insertion order


# --- unacknowledged() ------------------------------------------------------

def test_unacknowledged_filters_acked_alerts():
    am = _manager(
        _alert("a", acknowledged=False),
        _alert("b", acknowledged=True),
        _alert("c", acknowledged=False),
    )
    assert [a.alert_id for a in am.unacknowledged()] == ["a", "c"]


def test_unacknowledged_empty_when_all_acked():
    assert _manager(_alert("a", acknowledged=True)).unacknowledged() == []


# --- summary() -------------------------------------------------------------

def test_summary_counts_and_level_breakdown():
    am = _manager(
        _alert("i", level="info", ts=1.0),
        _alert("w", level="warning", ts=2.0, acknowledged=True),
        _alert("e1", level="error", ts=3.0),
        _alert("e2", level="error", ts=4.0),
        _alert("c", level="critical", ts=5.0),
    )
    summary = am.summary()
    assert summary["total"] == 5
    assert summary["unacknowledged"] == 4
    assert summary["by_level"] == {
        "info": 1, "warning": 1, "error": 2, "critical": 1,
    }


def test_summary_recent_is_top_five_as_dicts():
    alerts = [_alert(f"a{i}", ts=float(i)) for i in range(7)]
    recent = _manager(*alerts).summary()["recent"]
    assert len(recent) == 5
    assert [d["alert_id"] for d in recent] == ["a6", "a5", "a4", "a3", "a2"]
    assert all(isinstance(d, dict) for d in recent)
    assert recent[0] == asdict(alerts[6])


def test_summary_by_level_ignores_unknown_levels():
    summary = _manager(_alert("x", level="debug")).summary()
    assert summary["total"] == 1
    assert summary["by_level"] == {
        "info": 0, "warning": 0, "error": 0, "critical": 0,
    }


def test_summary_on_empty_store():
    assert _manager().summary() == {
        "total": 0,
        "unacknowledged": 0,
        "by_level": {"info": 0, "warning": 0, "error": 0, "critical": 0},
        "recent": [],
    }


def test_summary_does_not_mutate_store():
    am = _manager(_alert("a", ts=1.0), _alert("b", ts=2.0))
    before = list(am.alerts)
    am.summary()
    assert am.alerts == before


# --- hermeticity guard -----------------------------------------------------

def test_pure_helpers_never_reach_io_methods(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a pure helper reached an I/O method")

    monkeypatch.setattr(AlertManager, "_load", boom)
    monkeypatch.setattr(AlertManager, "_save_alert", boom)
    monkeypatch.setattr(AlertManager, "_notify", boom)

    am = _manager(_alert("a", ts=1.0), _alert("b", ts=2.0, acknowledged=True))
    am.recent()
    am.unacknowledged()
    am.summary()
