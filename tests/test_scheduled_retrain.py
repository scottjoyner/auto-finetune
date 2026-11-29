"""Hermetic tests for src.scheduled_retrain's pure/configuration surface.

No pipeline subprocesses, GPU probes, notifications or external services are
started. State lives under tmp_path and every clock/process/freshness
dependency is patched, so these tests are safe to run offline and in parallel.
"""
from __future__ import annotations

import inspect
import json
import os
import subprocess
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src import scheduled_retrain as sr
from src.config import Config
from src.scheduled_retrain import (
    ScheduleConfig,
    ScheduledRetrainer,
    ScheduleState,
    main,
)


@pytest.fixture
def retrainer(tmp_path):
    """A retrainer whose state and alerts live entirely in tmp_path."""
    cfg = Config(raw={"paths": {"analysis_dir": str(tmp_path)}})
    return ScheduledRetrainer(cfg)


def _fixed_clock(value=100.0):
    """Patch sr.time with a clock that never advances."""
    return SimpleNamespace(time=lambda: value)


# --- import surface ---------------------------------------------------------

def test_import_surface():
    assert sr.ScheduleConfig is ScheduleConfig
    assert sr.ScheduleState is ScheduleState
    assert sr.ScheduledRetrainer is ScheduledRetrainer
    assert callable(main)


# --- dataclass defaults ------------------------------------------------------

def test_schedule_config_defaults():
    assert asdict(ScheduleConfig()) == {
        "interval_hours": 6.0,
        "min_new_data": 50,
        "max_staleness_hours": 24.0,
        "require_gpu_free": True,
        "require_data_fresh": True,
        "notify_on_train": True,
        "notify_on_skip": False,
        "max_consecutive_failures": 3,
    }


def test_schedule_config_overrides():
    cfg = ScheduleConfig(interval_hours=1.5, require_gpu_free=False, notify_on_skip=True)
    assert cfg.interval_hours == 1.5
    assert cfg.require_gpu_free is False
    assert cfg.notify_on_skip is True
    # Unspecified fields keep their defaults.
    assert cfg.min_new_data == 50


def test_schedule_state_defaults():
    assert asdict(ScheduleState()) == {
        "last_run": 0.0,
        "last_train": 0.0,
        "runs_completed": 0,
        "runs_skipped": 0,
        "runs_failed": 0,
        "consecutive_failures": 0,
        "current_status": "idle",
        "last_error": None,
    }


# --- signatures -------------------------------------------------------------

def test_main_signature():
    sig = inspect.signature(main)
    assert list(sig.parameters) == ["argv"]
    assert sig.parameters["argv"].default is None


def test_decision_signatures():
    assert list(inspect.signature(ScheduledRetrainer._should_run).parameters) == ["self"]
    assert list(inspect.signature(ScheduledRetrainer._gpu_available).parameters) == ["self"]


# --- state persistence (tmp_path only) --------------------------------------

def test_load_state_missing_file(retrainer):
    assert retrainer.state == ScheduleState()
    assert not os.path.exists(retrainer.state_path)


def test_state_round_trip(retrainer):
    retrainer.state = ScheduleState(
        last_run=100.0, last_train=90.0, runs_completed=2, runs_skipped=1,
        runs_failed=1, consecutive_failures=1, current_status="error",
        last_error="boom",
    )
    retrainer._save_state()
    with open(retrainer.state_path) as f:
        on_disk = json.load(f)
    assert on_disk["last_train"] == 90.0
    assert on_disk["last_error"] == "boom"

    # A fresh instance rehydrates from the same (temporary) state file.
    assert ScheduledRetrainer(retrainer.cfg).state == retrainer.state


def test_load_state_ignores_unknown_keys(retrainer):
    with open(retrainer.state_path, "w") as f:
        json.dump({"runs_completed": 7, "bogus_field": "nope"}, f)
    state = ScheduledRetrainer(retrainer.cfg).state
    assert state.runs_completed == 7
    assert not hasattr(state, "bogus_field")


def test_load_state_corrupt_file_falls_back_to_defaults(retrainer):
    with open(retrainer.state_path, "w") as f:
        f.write("not json at all")
    assert ScheduledRetrainer(retrainer.cfg).state == ScheduleState()


# --- GPU gate (all external probes patched) ---------------------------------

def test_gpu_available_bypasses_probes_when_not_required(retrainer, monkeypatch):
    retrainer.schedule.require_gpu_free = False
    monkeypatch.setattr(
        sr, "unmanaged_training_processes",
        lambda _: pytest.fail("GPU probe should be skipped"),
    )
    assert retrainer._gpu_available() is True


def test_gpu_available_false_for_unmanaged_process(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "unmanaged_training_processes", lambda _: [{"pid": 123}])
    assert retrainer._gpu_available() is False


def test_gpu_available_false_for_pgrep_match(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "unmanaged_training_processes", lambda _: [])
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="1234\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert retrainer._gpu_available() is False
    assert calls == [["pgrep", "-f", "src.cli train"]]


def test_gpu_available_true_when_no_trainer_found(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "unmanaged_training_processes", lambda _: [])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout="",
    ))
    assert retrainer._gpu_available() is True


# --- _should_run decision table --------------------------------------------

def test_should_run_interval_not_elapsed(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "time", _fixed_clock())
    retrainer.state.last_run = 90.0  # only 10s ago; interval is 6h
    monkeypatch.setattr(retrainer, "_gpu_available",
                        lambda: pytest.fail("GPU check should be skipped"))
    ok, reason = retrainer._should_run()
    assert ok is False
    assert "Interval not elapsed" in reason


def test_should_run_gpu_busy(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "time", _fixed_clock())
    retrainer.schedule.interval_hours = 0
    monkeypatch.setattr(retrainer, "_gpu_available", lambda: False)
    ok, reason = retrainer._should_run()
    assert ok is False
    assert reason == "GPU not available (training in progress)"


def test_should_run_too_many_consecutive_failures(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "time", _fixed_clock())
    retrainer.schedule.interval_hours = 0
    monkeypatch.setattr(retrainer, "_gpu_available", lambda: True)
    retrainer.state.consecutive_failures = 3
    ok, reason = retrainer._should_run()
    assert ok is False
    assert "Too many consecutive failures" in reason


def test_should_run_critical_staleness(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "time", _fixed_clock())
    retrainer.schedule.interval_hours = 0
    monkeypatch.setattr(retrainer, "_gpu_available", lambda: True)
    monkeypatch.setattr(sr, "assess_freshness",
                        lambda cfg: SimpleNamespace(overall_staleness="critical"))
    ok, reason = retrainer._should_run()
    assert ok is False
    assert reason == "Data critically stale"


def test_should_run_freshness_error_is_tolerated(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "time", _fixed_clock())
    retrainer.schedule.interval_hours = 0
    monkeypatch.setattr(retrainer, "_gpu_available", lambda: True)

    def boom(cfg):
        raise RuntimeError("no freshness data")

    monkeypatch.setattr(sr, "assess_freshness", boom)
    assert retrainer._should_run() == (True, "OK")


def test_should_run_ok(retrainer, monkeypatch):
    monkeypatch.setattr(sr, "time", _fixed_clock())
    retrainer.schedule.interval_hours = 0
    monkeypatch.setattr(retrainer, "_gpu_available", lambda: True)
    monkeypatch.setattr(sr, "assess_freshness",
                        lambda cfg: SimpleNamespace(overall_staleness="fresh"))
    assert retrainer._should_run() == (True, "OK")


# --- run() skip path (no subprocess) ----------------------------------------

def test_run_skipped_without_starting_pipeline(retrainer, monkeypatch):
    monkeypatch.setattr(retrainer, "_should_run", lambda: (False, "test skip"))
    monkeypatch.setattr(sr.subprocess, "run",
                        lambda *a, **k: pytest.fail("pipeline must not start"))
    fired = []
    monkeypatch.setattr(retrainer.alerts, "fire", lambda *a: fired.append(a))

    assert retrainer.run() == {"status": "skipped", "reason": "test skip"}
    assert retrainer.state.runs_skipped == 1
    assert retrainer.state.current_status == "waiting"
    assert fired == []  # notify_on_skip defaults to False


def test_run_skipped_notifies_when_enabled(retrainer, monkeypatch):
    retrainer.schedule.notify_on_skip = True
    monkeypatch.setattr(retrainer, "_should_run", lambda: (False, "busy"))
    monkeypatch.setattr(sr.subprocess, "run",
                        lambda *a, **k: pytest.fail("pipeline must not start"))
    fired = []
    monkeypatch.setattr(retrainer.alerts, "fire", lambda *a: fired.append(a))

    retrainer.run()
    assert fired == [("info", "scheduler", "Skipped: busy")]
