"""Hermetic tests for src.scheduler.main() CLI dispatch.

main() is the boundary between src.cli and the scheduler's heavy machinery: it
picks a command from argv[1], prints a short report and maps the outcome to an
exit code. These tests pin that contract with a fully stubbed Scheduler -- no
state file, no subprocess, no GPU, no sleep -- so a future dispatcher cannot
silently turn `scheduler-run` back into `scheduler-status`, drop --dry-run, or
print the help text for a flagged command.
"""
from __future__ import annotations

import copy

import pytest
from conftest import make_cfg

import src.scheduler as S


_BASE_STATE = S.SchedulerState(
    last_run=123.5,
    last_harvest=100.0,
    last_train=110.0,
    last_deploy=120.0,
    runs_completed=7,
    runs_failed=2,
    current_phase="idle",
    last_error="previous failure",
)


@pytest.fixture
def dispatch(monkeypatch, tmp_path):
    """Stub every Scheduler method main() reaches; return cfg/calls/box."""
    calls = {"run_once": [], "loop": []}
    box = {
        "state": copy.deepcopy(_BASE_STATE),
        "result": S.RunResult(True, "complete", "ok", 0.0),
    }

    def fake_load_state(self):
        return copy.deepcopy(box["state"])

    def fake_save_state(self):
        pass

    def fake_run_once(self, dry_run=False):
        calls["run_once"].append(dry_run)
        return box["result"]

    def fake_loop(self, interval=3600):
        calls["loop"].append(interval)

    monkeypatch.setattr(S.Scheduler, "_load_state", fake_load_state)
    monkeypatch.setattr(S.Scheduler, "_save_state", fake_save_state)
    monkeypatch.setattr(S.Scheduler, "run_once", fake_run_once)
    monkeypatch.setattr(S.Scheduler, "loop", fake_loop)

    cfg = make_cfg(paths={"analysis_dir": str(tmp_path / "analysis")})
    return {"cfg": cfg, "calls": calls, "box": box}


# --- command selection ------------------------------------------------------

def test_no_command_defaults_to_status(dispatch, capsys):
    rc = S.main(dispatch["cfg"], ["scheduler"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[scheduler-status]" in out
    assert dispatch["calls"]["run_once"] == []


def test_main_forwards_cfg_to_scheduler(dispatch, monkeypatch):
    seen = {}
    real_init = S.Scheduler.__init__

    def spy(self, cfg):
        seen["cfg"] = cfg
        real_init(self, cfg)

    monkeypatch.setattr(S.Scheduler, "__init__", spy)
    assert S.main(dispatch["cfg"], ["scheduler", "scheduler-status"]) == 0
    assert seen["cfg"] is dispatch["cfg"]


def test_unknown_command_prints_help_without_running(dispatch, capsys):
    rc = S.main(dispatch["cfg"], ["scheduler", "bogus"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Commands: scheduler-status | scheduler-run" in out
    assert dispatch["calls"] == {"run_once": [], "loop": []}


@pytest.mark.parametrize("argv,expected", [
    (["scheduler", "scheduler-run", "--dry-run"], "run_once"),
    (["scheduler", "scheduler-loop", "--interval=60"], "loop"),
    (["scheduler", "scheduler-status", "--dry-run"], "status"),
])
def test_flagged_commands_do_not_fall_through_to_help(dispatch, capsys,
                                                      argv, expected):
    """Regression: a flag used to make every command print help and exit 0."""
    rc = S.main(dispatch["cfg"], argv)
    out = capsys.readouterr().out
    assert rc == 0
    assert "Commands:" not in out
    if expected == "run_once":
        assert dispatch["calls"]["run_once"] == [True]
    elif expected == "loop":
        assert dispatch["calls"]["loop"] == [60]
    else:
        assert "[scheduler-status]" in out


# --- scheduler-status ------------------------------------------------------

def test_status_reports_full_state(dispatch, capsys):
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-status"])
    out = capsys.readouterr().out
    assert rc == 0
    for line in (
        "[scheduler-status]",
        "  last_run: 123.5",
        "  runs_completed: 7",
        "  runs_failed: 2",
        "  current_phase: idle",
        "  last_error: previous failure",
    ):
        assert line in out


def test_status_omits_last_error_line_when_clear(dispatch, capsys):
    dispatch["box"]["state"].last_error = None
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-status"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "last_error" not in out


# --- scheduler-run ---------------------------------------------------------

def test_run_calls_run_once_and_returns_zero_on_success(dispatch, capsys):
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert dispatch["calls"]["run_once"] == [False]
    assert "[scheduler-run] success=True phase=complete" in out
    assert "  message: ok" in out


def test_run_returns_one_when_pipeline_fails(dispatch, capsys):
    dispatch["box"]["result"] = S.RunResult(
        False, "candidate", "candidate failed", 0.0)
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-run"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[scheduler-run] success=False phase=candidate" in out
    assert "  message: candidate failed" in out


def test_run_omits_stats_blocks_when_absent(dispatch, capsys):
    S.main(dispatch["cfg"], ["scheduler", "scheduler-run"])
    out = capsys.readouterr().out
    assert "  harvest:" not in out
    assert "  candidate " not in out
    assert "  train:" not in out
    assert "  deploy:" not in out


def test_run_prints_every_stats_block(dispatch, capsys):
    dispatch["box"]["result"] = S.RunResult(
        True, "complete", "ok", 0.0,
        harvest_stats={"total_new": 12},
        candidate_stats={
            "candidate_id": "cid123",
            "partitions": {"ssd": {"n_train": 90, "n_eval": 10}},
            "audits": {"ssd": {"status": "clean"}},
            "skipped_stages": ["train", "eval"],
        },
        train_stats={"winner": "ssd"},
        deploy_stats={"deployed": True},
    )
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "  harvest: {'total_new': 12}" in out
    assert "  candidate cid123 (pre-validated)" in out
    assert "    ssd: train=90 eval=10 contamination=clean" in out
    assert "    skipped: train, eval" in out
    assert "  train: {'winner': 'ssd'}" in out
    assert "  deploy: {'deployed': True}" in out


def test_run_candidate_stats_tolerate_missing_sections(dispatch, capsys):
    dispatch["box"]["result"] = S.RunResult(
        True, "dry-run", "ok", 0.0,
        candidate_stats={
            "candidate_id": "cid",
            "partitions": {"nas5": {"n_train": 4, "n_eval": 1}},
        },
    )
    assert S.main(dispatch["cfg"], ["scheduler", "scheduler-run"]) == 0
    out = capsys.readouterr().out
    assert "    nas5: train=4 eval=1 contamination=?" in out
    assert "    skipped: " in out


# --- scheduler-loop --------------------------------------------------------

def test_loop_uses_default_interval(dispatch):
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-loop"])
    assert rc == 0
    assert dispatch["calls"]["loop"] == [3600]
    assert dispatch["calls"]["run_once"] == []


def test_loop_honors_requested_interval(dispatch):
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-loop",
                                  "--interval=60"])
    assert rc == 0
    assert dispatch["calls"]["loop"] == [60]


@pytest.mark.parametrize("flag", ["--interval=abc", "--interval=0",
                                  "--interval=-1"])
def test_loop_rejects_invalid_interval(dispatch, capsys, flag):
    rc = S.main(dispatch["cfg"], ["scheduler", "scheduler-loop", flag])
    out = capsys.readouterr().out
    assert rc == 2
    assert "[error] --interval" in out
    assert dispatch["calls"]["loop"] == []
