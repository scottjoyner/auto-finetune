"""Hermetic, in-memory coverage for ``src.model_registry``.

Only the pure surface is exercised here:

* the ``ModelVersion`` / ``ABTest`` dataclasses (defaults, field shape,
  independent mutable defaults, JSON-serialisable ``asdict`` output), and
* version/A-B logic (registration IDs, ordering and status filtering,
  promotion/retirement, metric merging, A-B accumulation and winner choice,
  and summary counting).

Every registry is built without ``__init__``, so no config is loaded and no
JSON registry file is opened. ``_save`` is replaced with an in-memory stub and
``atomic_write_json`` is patched to fail if any code path tries to persist.
``time.time`` is replaced with a deterministic fake. No DB, network, GPU,
subprocess, or wall-clock sleeps are used.
"""
from __future__ import annotations

import json
from dataclasses import asdict, fields, is_dataclass
from types import SimpleNamespace

import pytest

from src import model_registry as MR
from src.model_registry import ABTest, ModelRegistry, ModelVersion


class FakeClock:
    """Deterministic, monotonically advancing stand-in for time.time()."""

    def __init__(self, start: float = 1000.0, step: float = 0.0):
        self.now = start
        self.step = step

    def time(self) -> float:
        value = self.now
        self.now += self.step
        return value


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(MR, "time", fake)
    return fake


@pytest.fixture
def no_disk(monkeypatch):
    """Guard: any attempt to persist a registry is a test failure."""
    def fail(*args, **kwargs):
        raise AssertionError("pure registry tests must not write to disk")

    monkeypatch.setattr(MR, "atomic_write_json", fail)


def make_registry():
    """Build a ModelRegistry with no __init__ and no persistence."""
    reg = object.__new__(ModelRegistry)
    reg.cfg = SimpleNamespace()
    reg.registry_path = "/never/touched/model-registry.json"
    reg._versions = {}
    reg._ab_tests = {}
    reg._save = lambda: None
    return reg


def version(vid: str, created_at: float, status: str = "candidate", **kwargs) -> ModelVersion:
    data = dict(
        version_id=vid, label=vid, checkpoint_path=f"/ckpt/{vid}",
        base_model="base", created_at=created_at, status=status,
    )
    data.update(kwargs)
    return ModelVersion(**data)


def ab_test(tid: str, a: str, b: str, start: float, **kwargs) -> ABTest:
    data = dict(test_id=tid, version_a=a, version_b=b, start_time=start)
    data.update(kwargs)
    return ABTest(**data)


# --- dataclasses --------------------------------------------------------------

def test_model_version_field_order_and_defaults():
    mv = ModelVersion(
        version_id="v1", label="alpha", checkpoint_path="/ckpt/v1",
        base_model="base", created_at=1.5,
    )
    assert is_dataclass(mv)
    assert [f.name for f in fields(mv)] == [
        "version_id", "label", "checkpoint_path", "base_model", "created_at",
        "metrics", "status", "parent_version", "notes", "ab_test_group",
    ]
    assert mv.metrics == {}
    assert mv.status == "candidate"
    assert mv.parent_version is None
    assert mv.notes == ""
    assert mv.ab_test_group is None


def test_model_version_explicit_values_and_asdict():
    mv = ModelVersion(
        "v2", "beta", "/ckpt/v2", "other-base", 2.0,
        {"score": 0.75}, "active", "v1", "promoted", "ab-9",
    )
    d = asdict(mv)
    assert d == {
        "version_id": "v2", "label": "beta", "checkpoint_path": "/ckpt/v2",
        "base_model": "other-base", "created_at": 2.0,
        "metrics": {"score": 0.75}, "status": "active",
        "parent_version": "v1", "notes": "promoted", "ab_test_group": "ab-9",
    }
    assert json.loads(json.dumps(d)) == d


def test_model_version_mutable_defaults_are_not_shared():
    a = ModelVersion("a", "a", "/a", "base", 1.0)
    b = ModelVersion("b", "b", "/b", "base", 2.0)
    a.metrics["score"] = 1.0
    assert b.metrics == {}
    assert a.metrics is not b.metrics


def test_ab_test_field_order_and_defaults():
    ab = ABTest("ab-1", "a", "b", 7.0)
    assert is_dataclass(ab)
    assert [f.name for f in fields(ab)] == [
        "test_id", "version_a", "version_b", "start_time", "end_time",
        "metrics_a", "metrics_b", "winner", "status",
    ]
    assert ab.end_time is None
    assert ab.metrics_a == {}
    assert ab.metrics_b == {}
    assert ab.winner is None
    assert ab.status == "running"


def test_ab_test_explicit_values_asdict_and_independent_metrics():
    ab = ABTest(
        "ab-2", "a", "b", 1.0, 2.0,
        {"score": 0.4}, {"score": 0.9}, "b", "completed",
    )
    assert asdict(ab) == {
        "test_id": "ab-2", "version_a": "a", "version_b": "b",
        "start_time": 1.0, "end_time": 2.0,
        "metrics_a": {"score": 0.4}, "metrics_b": {"score": 0.9},
        "winner": "b", "status": "completed",
    }
    ab.metrics_a["score"] = 0.0
    assert ab.metrics_b == {"score": 0.9}
    assert ABTest("x", "a", "b", 0.0).metrics_a == {}


# --- registration / version selection ----------------------------------------

def test_register_uses_deterministic_ids_and_clock(clock, no_disk):
    reg = make_registry()
    clock.now = 1700000000.5
    vid = reg.register("alpha", "/ckpt/a", "my-base", {"score": 0.5},
                       parent="parent-1", notes="note")
    assert vid == "alpha-1700000000"
    mv = reg.get(vid)
    assert mv == ModelVersion(
        version_id=vid, label="alpha", checkpoint_path="/ckpt/a",
        base_model="my-base", created_at=1700000000.5,
        metrics={"score": 0.5}, status="candidate",
        parent_version="parent-1", notes="note",
    )
    clock.now = 1700000001.9
    other = reg.register("alpha", "/ckpt/b", "my-base")
    assert other == "alpha-1700000001"
    assert other != vid
    assert reg.get(other).metrics == {}


def test_list_versions_sorts_by_created_at_and_filters_status(no_disk):
    reg = make_registry()
    old = version("old", 1.0, status="retired")
    newest = version("newest", 3.0, status="testing")
    middle = version("middle", 2.0)
    reg._versions = {"old": old, "newest": newest, "middle": middle}
    assert reg.list_versions() == [newest, middle, old]
    assert reg.list_versions(status="candidate") == [middle]
    assert reg.list_versions(status="testing") == [newest]
    assert reg.list_versions(status="retired") == [old]
    assert reg.list_versions(status="missing") == []
    assert reg.get("middle") is middle
    assert reg.get("absent") is None

    # Equal timestamps keep insertion order (stable reverse sort).
    reg._versions = {"first": version("first", 5.0), "second": version("second", 5.0)}
    assert [v.version_id for v in reg.list_versions()] == ["first", "second"]


def test_promote_retire_and_active_version(no_disk):
    reg = make_registry()
    a = version("a", 1.0)
    b = version("b", 2.0)
    reg._versions = {"a": a, "b": b}
    assert reg.promote("absent") is False
    assert reg.retire("absent") is False
    assert reg.active_version() is None
    assert reg.promote("a") is True
    assert a.status == "active"
    assert reg.active_version() is a
    assert reg.promote("b") is True
    assert a.status == "retired"
    assert b.status == "active"
    assert reg.active_version() is b
    # Re-promoting the current active version must not retire itself.
    assert reg.promote("b") is True
    assert b.status == "active"
    assert reg.retire("b") is True
    assert b.status == "retired"
    assert reg.active_version() is None


def test_update_metrics_merges_without_replacing(no_disk):
    reg = make_registry()
    mv = version("v", 1.0, metrics={"score": 0.1})
    reg._versions = {"v": mv}
    assert reg.update_metrics("absent", {"score": 1.0}) is False
    assert mv.metrics == {"score": 0.1}
    assert reg.update_metrics("v", {"score": 0.4, "loss": 0.2}) is True
    assert mv.metrics == {"score": 0.4, "loss": 0.2}


# --- A/B tests ----------------------------------------------------------------

def test_start_ab_test_labels_both_versions(clock, no_disk):
    reg = make_registry()
    reg._versions = {"a": version("a", 1.0), "b": version("b", 2.0)}
    clock.now = 50.0
    assert reg.start_ab_test("a", "absent") is None
    assert reg._ab_tests == {}
    assert reg.get("a").status == "candidate"
    tid = reg.start_ab_test("a", "b")
    assert tid == "ab-50"
    ab = reg.get_ab_test(tid)
    assert ab.version_a == "a"
    assert ab.version_b == "b"
    assert ab.start_time == 50.0
    assert ab.status == "running"
    for vid in ("a", "b"):
        assert reg.get(vid).status == "testing"
        assert reg.get(vid).ab_test_group == tid
    assert reg.get_ab_test("absent") is None


def test_list_ab_tests_sorts_and_filters(no_disk):
    reg = make_registry()
    older = ab_test("old", "a", "b", 1.0, status="completed")
    newer = ab_test("new", "a", "b", 3.0)
    middle = ab_test("mid", "a", "b", 2.0)
    reg._ab_tests = {"old": older, "new": newer, "mid": middle}
    assert reg.list_ab_tests() == [newer, middle, older]
    assert reg.list_ab_tests(status="running") == [newer, middle]
    assert reg.list_ab_tests(status="completed") == [older]
    assert reg.list_ab_tests(status="cancelled") == []


def test_record_ab_metric_accumulates_sum_and_count(no_disk):
    reg = make_registry()
    ab = ab_test("t", "a", "b", 1.0)
    reg._ab_tests = {"t": ab}
    assert reg.record_ab_metric("absent", "a", "score", 1.0) is False
    assert reg.record_ab_metric("t", "absent", "score", 1.0) is False
    assert reg.record_ab_metric("t", "c", "score", 1.0) is False
    assert ab.metrics_a == {}
    assert reg.record_ab_metric("t", "a", "score", 0.4) is True
    assert reg.record_ab_metric("t", "a", "score", 0.2) is True
    assert reg.record_ab_metric("t", "b", "score", 0.9) is True
    assert reg.record_ab_metric("t", "b", "loss", 3.0) is True
    assert ab.metrics_a["score"] == pytest.approx(0.6)
    assert ab.metrics_a["score_count"] == 2
    assert ab.metrics_b == {"score": 0.9, "score_count": 1, "loss": 3.0, "loss_count": 1}
    ab.status = "completed"
    assert reg.record_ab_metric("t", "a", "score", 1.0) is False
    assert ab.metrics_a["score"] == pytest.approx(0.6)


def test_complete_ab_test_promotes_highest_average_winner(clock, no_disk):
    reg = make_registry()
    a = version("a", 1.0, status="testing")
    b = version("b", 2.0, status="testing")
    prior = version("prior", 0.0, status="active")
    reg._versions = {"prior": prior, "a": a, "b": b}
    ab = ab_test(
        "t", "a", "b", 1.0,
        metrics_a={"score": 0.6, "score_count": 2},
        metrics_b={"score": 0.9, "score_count": 1},
    )
    reg._ab_tests = {"t": ab}
    clock.now = 99.0
    assert reg.complete_ab_test("absent") is None
    assert reg.complete_ab_test("t") == "b"
    assert ab.status == "completed"
    assert ab.end_time == 99.0
    assert ab.winner == "b"
    assert b.status == "active"
    assert a.status == "retired"
    assert prior.status == "retired"
    assert reg.active_version() is b
    assert reg.complete_ab_test("t") is None


def test_complete_ab_test_tie_favours_a_and_handles_missing_counts(clock, no_disk):
    reg = make_registry()
    reg._versions = {"a": version("a", 1.0, status="testing"),
                     "b": version("b", 2.0, status="testing")}
    # No recorded metrics at all: both averages are zero, so A wins the tie.
    tie = ab_test("tie", "a", "b", 1.0)
    reg._ab_tests = {"tie": tie}
    assert reg.complete_ab_test("tie") == "a"
    assert tie.winner == "a"
    assert reg.get("a").status == "active"
    assert reg.get("b").status == "retired"
    assert tie.metrics_a == {}
    assert tie.metrics_b == {}

    # A metric without a _count entry falls back to a divisor of one.
    reg._versions = {"a": version("a", 1.0), "b": version("b", 2.0)}
    bare = ab_test("bare", "a", "b", 1.0, metrics_a={"score": 0.75})
    reg._ab_tests = {"bare": bare}
    assert reg.complete_ab_test("bare") == "a"
    assert bare.winner == "a"


# --- summary ------------------------------------------------------------------

def test_summary_counts_all_buckets(no_disk):
    reg = make_registry()
    reg._versions = {
        "active": version("active", 5.0, status="active"),
        "c1": version("c1", 1.0),
        "c2": version("c2", 2.0),
        "testing": version("testing", 3.0, status="testing"),
        "retired": version("retired", 4.0, status="retired"),
    }
    reg._ab_tests = {
        "run1": ab_test("run1", "c1", "c2", 1.0),
        "run2": ab_test("run2", "c1", "c2", 2.0),
        "done": ab_test("done", "c1", "c2", 3.0, status="completed"),
    }
    assert reg.summary() == {
        "total_versions": 5,
        "active": "active",
        "candidates": 2,
        "testing": 1,
        "retired": 1,
        "ab_tests_running": 2,
        "ab_tests_completed": 1,
    }
