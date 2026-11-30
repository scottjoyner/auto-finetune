"""Hermetic tests for the scheduled-retrain orchestrator internals.

These complement the CLI tests: every collaborator that can touch the host
(process table, GPU leases, freshness scans, alert delivery, state writes and
pipeline subprocesses) is replaced with an in-memory double. Only ``tmp_path``
is used for state-file reads; no training, network or pgrep happens here.
"""
from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_cfg

from src import scheduled_retrain as SR


class FakeAlerts:
    def __init__(self):
        self.fired = []

    def fire(self, level, source, message, metadata=None):
        self.fired.append((level, source, message))


@pytest.fixture
def guard_open(tmp_path, monkeypatch):
    """Allow file reads only inside this test's private tmp_path."""
    real_open = builtins.open
    root = str(tmp_path)

    def guarded(path, *args, **kwargs):
        if not str(path).startswith(root):
            raise AssertionError(f"unexpected host file IO: {path!r}")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)
    return tmp_path


@pytest.fixture
def orch(tmp_path, guard_open, monkeypatch):
    """Return a retrainer plus the recorders for its mocked collaborators."""
    cfg = make_cfg(paths={"analysis_dir": str(tmp_path / "analysis")})
    (tmp_path / "analysis").mkdir()

    alerts = FakeAlerts()
    writes = []
    calls = {"freshness": [], "pgrep": [], "unmanaged": [], "subprocess": []}
    results = SimpleNamespace(
        pgrep=subprocess.CompletedProcess([], 1, "", ""),
        pipeline=subprocess.CompletedProcess([], 0),
    )

    monkeypatch.setattr(SR, "AlertManager", lambda cfg: alerts)
    monkeypatch.setattr(SR, "atomic_write_json",
                        lambda path, payload: writes.append((path, json.loads(
                            json.dumps(payload)))))
    monkeypatch.setattr(SR, "assess_freshness",
                        lambda cfg: calls["freshness"].append(cfg) or _fresh())
    monkeypatch.setattr(SR, "unmanaged_training_processes",
                        lambda directory: calls["unmanaged"].append(directory) or [])

    # _gpu_available() imports subprocess locally but resolves the module
    # attribute at call time, so one fake covers both pgrep and the pipeline.
    def fake_run(argv, **kwargs):
        if argv[:1] == ["pgrep"]:
            calls["pgrep"].append((argv, kwargs))
            return results.pgrep
        calls["subprocess"].append((argv, kwargs))
        return results.pipeline

    monkeypatch.setattr(subprocess, "run", fake_run)

    return SimpleNamespace(cfg=cfg, alerts=alerts, writes=writes, calls=calls,
                           results=results, tmp_path=tmp_path)


def _fresh(staleness="fresh"):
    class Report:
        overall_staleness = staleness

    return Report()


def _retrain(orch, **overrides):
    schedule = SR.ScheduleConfig(**overrides)
    return SR.ScheduledRetrainer(orch.cfg, schedule)


# --- state loading and saving ----------------------------------------------

def test_init_defaults_to_fresh_state_when_no_state_file(orch):
    r = _retrain(orch)
    assert r.state == SR.ScheduleState()
    assert r.state_path == str(orch.tmp_path / "analysis" / "scheduled-retrain-state.json")
    assert orch.writes == []


def test_load_state_keeps_known_fields_and_drops_unknown(orch):
    state_path = Path(orch.tmp_path / "analysis" / "scheduled-retrain-state.json")
    state_path.write_text(json.dumps({
        "last_run": 100.0, "runs_completed": 3, "current_status": "idle",
        "last_error": None, "bogus_field": "ignored",
    }))
    r = _retrain(orch)
    assert r.state.last_run == 100.0
    assert r.state.runs_completed == 3
    assert not hasattr(r.state, "bogus_field")


@pytest.mark.parametrize("contents", ["not json", "{"])
def test_load_state_falls_back_on_corrupt_json(orch, contents):
    state_path = Path(orch.tmp_path / "analysis" / "scheduled-retrain-state.json")
    state_path.write_text(contents)
    r = _retrain(orch)
    assert r.state == SR.ScheduleState()


def test_load_state_falls_back_when_read_raises(orch, monkeypatch):
    def forbidden(path, *args, **kwargs):
        raise OSError("state file unreadable")

    monkeypatch.setattr(builtins, "open", forbidden)
    r = _retrain(orch)
    assert r.state == SR.ScheduleState()


def test_save_state_writes_asdict_atomically(orch):
    r = _retrain(orch)
    r.state.runs_completed = 4
    r._save_state()
    assert orch.writes == [(r.state_path, {
        "last_run": 0.0, "last_train": 0.0, "runs_completed": 4,
        "runs_skipped": 0, "runs_failed": 0, "consecutive_failures": 0,
        "current_status": "idle", "last_error": None,
    })]


# --- GPU availability -------------------------------------------------------

def test_gpu_check_short_circuits_when_not_required(orch):
    r = _retrain(orch, require_gpu_free=False)
    assert r._gpu_available() is True
    assert orch.calls["unmanaged"] == []
    assert orch.calls["pgrep"] == []


def test_gpu_busy_when_unmanaged_trainer_exists(orch, monkeypatch):
    monkeypatch.setattr(SR, "unmanaged_training_processes", lambda d: [{"pid": 7}])
    r = _retrain(orch)
    assert r._gpu_available() is False
    assert orch.calls["pgrep"] == []


def test_gpu_busy_when_pgrep_finds_training(orch):
    orch.results.pgrep = subprocess.CompletedProcess([], 0, "123\n", "")
    r = _retrain(orch)
    assert r._gpu_available() is False
    assert orch.calls["pgrep"] == [(["pgrep", "-f", "src.cli train"], {
        "capture_output": True, "text": True, "timeout": 5,
    })]


def test_gpu_available_when_checks_raise_or_find_nothing(orch, monkeypatch):
    def raise_error(*a, **k):
        raise OSError("host unavailable")

    monkeypatch.setattr(SR, "unmanaged_training_processes", raise_error)
    monkeypatch.setattr(subprocess, "run", raise_error)
    r = _retrain(orch)
    assert r._gpu_available() is True


# --- scheduling decision ----------------------------------------------------

def test_should_run_rejects_unelapsed_interval(orch):
    r = _retrain(orch, interval_hours=100)
    r.state.last_run = time.time()
    ok, reason = r._should_run()
    assert ok is False
    assert "Interval not elapsed" in reason
    assert orch.calls["pgrep"] == []


def test_should_run_rejects_busy_gpu(orch, monkeypatch):
    monkeypatch.setattr(SR, "unmanaged_training_processes", lambda d: [{"pid": 7}])
    r = _retrain(orch)
    ok, reason = r._should_run()
    assert (ok, reason) == (False, "GPU not available (training in progress)")


def test_should_run_rejects_too_many_failures(orch):
    r = _retrain(orch, max_consecutive_failures=2)
    r.state.consecutive_failures = 2
    ok, reason = r._should_run()
    assert ok is False and "consecutive failures" in reason


def test_should_run_rejects_critical_staleness(orch, monkeypatch):
    monkeypatch.setattr(SR, "assess_freshness", lambda cfg: _fresh("critical"))
    r = _retrain(orch)
    assert r._should_run() == (False, "Data critically stale")


def test_should_run_ignores_freshness_scan_errors(orch, monkeypatch):
    def boom(cfg):
        raise RuntimeError("no data dirs")

    monkeypatch.setattr(SR, "assess_freshness", boom)
    r = _retrain(orch)
    assert r._should_run() == (True, "OK")


def test_should_run_allows_when_every_gate_passes(orch):
    r = _retrain(orch)
    assert r._should_run() == (True, "OK")
    assert orch.calls["freshness"] == [orch.cfg]


def test_should_run_skips_freshness_when_disabled(orch):
    r = _retrain(orch, require_data_fresh=False)
    assert r._should_run() == (True, "OK")
    assert orch.calls["freshness"] == []


# --- one cycle --------------------------------------------------------------

def test_run_skipped_counts_and_optionally_notifies(orch, monkeypatch):
    monkeypatch.setattr(SR, "assess_freshness", lambda cfg: _fresh("critical"))

    quiet = _retrain(orch, notify_on_skip=False)
    assert quiet.run() == {"status": "skipped", "reason": "Data critically stale"}
    assert quiet.state.runs_skipped == 1
    assert quiet.state.current_status == "waiting"
    assert orch.alerts.fired == []
    assert orch.calls["subprocess"] == []

    loud = _retrain(orch, notify_on_skip=True)
    assert loud.run()["status"] == "skipped"
    assert orch.alerts.fired[-1] == (
        "info", "scheduler", "Skipped: Data critically stale",
    )


def test_run_completed_executes_four_stages_with_sandbox_env(orch, capsys):
    r = _retrain(orch, notify_on_train=True)
    result = r.run()
    assert result["status"] == "completed"
    assert result["duration"] >= 0
    assert "[scheduler] Starting scheduled retraining run" in capsys.readouterr().out

    stages = [argv for argv, _ in orch.calls["subprocess"]]
    assert [argv[-2:] for argv in stages] == [
        ["neo4j-traces", "--incremental"],
        ["clean", "--label=neo4j-traces"],
        ["format", "--label=neo4j-traces"],
        ["realtime-pipeline", "--mode=once"],
    ]
    assert all(argv[:3] == [sys.executable, "-m", "src.cli"] for argv in stages)
    for _, kwargs in orch.calls["subprocess"]:
        assert kwargs["cwd"] == os.path.dirname(
            os.path.dirname(os.path.abspath(SR.__file__)))
        env = kwargs["env"]
        assert env["PYTHONPATH"] == kwargs["cwd"]
        assert env["TRAIN_ALLOW_UNVERIFIED"] == "1"
        assert env["AF_SKIP_UNMANAGED_CHECK"] == "1"
        assert env["ROCM_PATH"] == "/opt/rocm"

    assert r.state.runs_completed == 1
    assert r.state.consecutive_failures == 0
    assert r.state.last_run > 0 and r.state.last_train > 0
    assert r.state.current_status == "idle"
    assert orch.alerts.fired[-1] == (
        "info", "scheduler", "Scheduled retraining completed",
    )


def test_run_completed_can_skip_notification(orch):
    assert _retrain(orch, notify_on_train=False).run()["status"] == "completed"
    assert orch.alerts.fired == []


def test_run_failed_records_error_and_alerts(orch, monkeypatch):
    def fail_on_train(argv, **kwargs):
        if "realtime-pipeline" in argv:
            raise RuntimeError("train exploded")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fail_on_train)
    r = _retrain(orch)
    assert r.run() == {"status": "failed", "error": "train exploded"}
    assert r.state.runs_failed == 1
    assert r.state.consecutive_failures == 1
    assert r.state.last_error == "train exploded"
    assert r.state.current_status == "error"
    assert orch.alerts.fired[-1] == (
        "error", "scheduler", "Scheduled retraining failed: train exploded",
    )


# --- run loop ---------------------------------------------------------------

def test_run_loop_sleeps_between_cycles_and_exits_on_keyboard_interrupt(
        orch, monkeypatch, capsys):
    sleeps = []
    results = iter([{"status": "skipped"}, {"status": "completed"}])

    r = _retrain(orch)
    monkeypatch.setattr(r, "run", lambda: next(results))
    monkeypatch.setattr(SR.time, "sleep", lambda seconds: sleeps.append(seconds)
                        or (_ for _ in ()).throw(KeyboardInterrupt()))

    r.run_loop(check_interval=7)
    assert sleeps == [7]
    assert r.state.current_status == "idle"
    text = capsys.readouterr().out
    assert "check every 7s" in text
    assert "[scheduler] Result: skipped" in text
    assert "[scheduler] Stopped by user" in text


def test_run_loop_swallows_unexpected_errors_and_keeps_going(orch, monkeypatch,
                                                             capsys):
    sleeps = []

    def run():
        if len(sleeps) == 0:
            raise RuntimeError("transient")
        raise KeyboardInterrupt()

    def sleep(seconds):
        sleeps.append(seconds)

    r = _retrain(orch)
    monkeypatch.setattr(r, "run", run)
    monkeypatch.setattr(SR.time, "sleep", sleep)
    r.run_loop(check_interval=2)
    assert sleeps == [2]
    assert "[scheduler] Error: transient" in capsys.readouterr().out
