"""Hermetic tests for the ``src.scheduled_retrain`` CLI entrypoint.

``main()`` is the only operator-facing surface of the scheduled retrainer.
These tests replace config loading and the retrainer itself with in-memory
doubles, so argument wiring, dispatch and output formatting can be pinned
without spawning a pipeline, touching a state file, pgrep-ing the host or
sleeping in the run loop. A guard fails any test that reaches for a real file
or subprocess.
"""
from __future__ import annotations

import builtins
import json
import subprocess
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from conftest import make_cfg

from src import scheduled_retrain as SR


class FakeRetrainer:
    """In-memory stand-in that records everything main() asks of it."""

    instances: list[FakeRetrainer] = []
    next_result: dict | None = None

    def __init__(self, cfg, schedule=None):
        self.cfg = cfg
        self.schedule = schedule
        self.result = type(self).next_result or {
            "status": "completed", "duration": 1.25,
        }
        self.runs = []
        self.loops = []
        type(self).instances.append(self)

    def run(self):
        self.runs.append(True)
        return self.result

    def run_loop(self, check_interval=300):
        self.loops.append(check_interval)


@pytest.fixture
def cli(monkeypatch):
    cfg = make_cfg(paths={"analysis_dir": "/virtual/analysis"})
    loaded = []
    FakeRetrainer.instances = []

    def fake_load(*args, **kwargs):
        loaded.append((args, kwargs))
        return cfg

    monkeypatch.setattr(SR, "load", fake_load)
    monkeypatch.setattr(SR, "ScheduledRetrainer", FakeRetrainer)
    return SimpleNamespace(cfg=cfg, loaded=loaded, instances=FakeRetrainer.instances)


@pytest.fixture(autouse=True)
def no_host_io(monkeypatch):
    """The CLI must run entirely against the doubles above."""
    def forbidden_open(path, *args, **kwargs):
        raise AssertionError(f"unexpected real file IO: {path!r}")

    def forbidden_run(*args, **kwargs):
        raise AssertionError(f"unexpected subprocess: {args!r}")

    monkeypatch.setattr(builtins, "open", forbidden_open)
    monkeypatch.setattr(subprocess, "run", forbidden_run)
    monkeypatch.setattr(subprocess, "Popen", forbidden_run)


def _instance(cli):
    assert len(cli.instances) == 1, "main() must construct exactly one retrainer"
    return cli.instances[0]


# --- one-shot dispatch ------------------------------------------------------

@pytest.mark.parametrize("argv", [[], ["--run"]])
def test_main_runs_one_cycle_and_prints_json(cli, capsys, argv):
    assert SR.main(argv) == 0
    assert cli.loaded == [((), {})]

    retrainer = _instance(cli)
    assert retrainer.cfg is cli.cfg
    assert retrainer.schedule == SR.ScheduleConfig(
        interval_hours=6.0, min_new_data=50,
    )
    assert retrainer.runs == [True]
    assert retrainer.loops == []

    out = capsys.readouterr().out
    assert json.loads(out) == {"status": "completed", "duration": 1.25}
    assert out == json.dumps({"status": "completed", "duration": 1.25}, indent=2) + "\n"


@pytest.mark.parametrize("flags", [
    ["--interval=12.5", "--min-new=7"],
    ["--interval", "3", "--min-new", "99"],
])
def test_main_forwards_interval_and_min_new(cli, capsys, flags):
    assert SR.main(["--run"] + flags) == 0
    schedule = _instance(cli).schedule
    expected = dict(zip(("interval_hours", "min_new_data"),
                        (12.5, 7) if flags[0].startswith("--interval=") else (3.0, 99)))
    assert {key: getattr(schedule, key) for key in expected} == expected
    assert _instance(cli).runs == [True]
    json.loads(capsys.readouterr().out)


def test_main_accepts_zero_and_negative_numbers(cli, capsys):
    """Flags are passed through verbatim; policy lives in ScheduleConfig."""
    assert SR.main(["--interval=-1", "--min-new=0"]) == 0
    schedule = _instance(cli).schedule
    assert schedule.interval_hours == -1
    assert schedule.min_new_data == 0
    json.loads(capsys.readouterr().out)


# --- loop dispatch ----------------------------------------------------------

def test_main_loop_uses_default_check_interval(cli, capsys):
    assert SR.main(["--loop"]) == 0
    retrainer = _instance(cli)
    assert retrainer.loops == [300]
    assert retrainer.runs == []
    assert capsys.readouterr().out == ""


def test_main_loop_forwards_check_interval(cli, capsys):
    assert SR.main(["--loop", "--check-interval=45"]) == 0
    assert _instance(cli).loops == [45]
    assert capsys.readouterr().out == ""


def test_loop_wins_when_both_run_flags_given(cli, capsys):
    assert SR.main(["--run", "--loop", "--check-interval=1"]) == 0
    retrainer = _instance(cli)
    assert retrainer.loops == [1]
    assert retrainer.runs == []
    assert capsys.readouterr().out == ""


# --- result reporting -------------------------------------------------------

@pytest.mark.parametrize("result", [
    {"status": "skipped", "reason": "Interval not elapsed: 2.0h remaining"},
    {"status": "failed", "error": "boom"},
])
def test_main_prints_any_result_without_changing_exit_code(cli, capsys,
                                                          monkeypatch, result):
    monkeypatch.setattr(FakeRetrainer, "next_result", result)
    assert SR.main([]) == 0
    assert _instance(cli).runs == [True]
    assert json.loads(capsys.readouterr().out) == result


def test_main_json_uses_str_fallback_for_non_serializable_values(cli, capsys,
                                                                monkeypatch):
    monkeypatch.setattr(FakeRetrainer, "next_result", {
        "status": "completed",
        "path": PurePosixPath("/virtual/state.json"),
    })
    assert SR.main([]) == 0

    out = capsys.readouterr().out
    assert json.loads(out) == {"status": "completed", "path": "/virtual/state.json"}
    assert '"path": "/virtual/state.json"' in out


# --- argument errors --------------------------------------------------------

@pytest.mark.parametrize("argv, expected", [
    (["--bogus"], "unrecognized arguments"),
    (["--interval=abc"], "invalid float value"),
    (["--min-new=nope"], "invalid int value"),
    (["--check-interval=soon"], "invalid int value"),
])
def test_main_rejects_bad_arguments_without_loading_config(cli, capsys, argv, expected):
    with pytest.raises(SystemExit) as exc:
        SR.main(argv)
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err
    assert cli.loaded == []
    assert cli.instances == []


def test_main_help_lists_all_cli_flags(cli, capsys):
    with pytest.raises(SystemExit) as exc:
        SR.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--run", "--loop", "--interval", "--check-interval", "--min-new"):
        assert flag in out
    assert cli.loaded == []
    assert cli.instances == []
