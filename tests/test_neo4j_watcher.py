"""Hermetic tests for src.neo4j_watcher.

No Neo4j server, subprocess, clock or real sleep is involved: every external
boundary is faked and all state files live under pytest's tmp_path.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import neo4j_watcher as W
from src.config import Config


class _StopWatch(BaseException):
    """Break out of watch()'s infinite loop at the first sleep()."""


def _config(tmp_path):
    """A Config whose raw dir is a temp directory (no writes to the repo)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    return Config(raw={"paths": {"raw_dir": str(raw_dir)}})


def _stop_after(calls_to_allow=1):
    """Return (fake_sleep, calls) where fake_sleep raises after N calls."""
    calls = []

    def fake_sleep(seconds):
        calls.append(seconds)
        if len(calls) >= calls_to_allow:
            raise _StopWatch

    return fake_sleep, calls


def _fake_run(calls, error=None):
    def run(*args, **kwargs):
        calls.append((args[0], kwargs))
        if error is not None:
            raise error
        return SimpleNamespace(returncode=0)

    return run


def _install_loop_controls(monkeypatch, fake_run, clock=None, sleeps=1):
    """Patch the clock, subprocess and sleep modules used by watch()."""
    fake_sleep, sleep_calls = _stop_after(sleeps)
    ticks = iter(clock or [1000.0, 1001.0, 1002.0, 1003.0])
    monkeypatch.setattr(W, "time", SimpleNamespace(
        sleep=fake_sleep, time=lambda: next(ticks),
    ))
    monkeypatch.setattr(W, "subprocess", SimpleNamespace(
        run=fake_run,
        TimeoutExpired=subprocess.TimeoutExpired,
        CalledProcessError=subprocess.CalledProcessError,
    ))
    return sleep_calls


# --------------------------------------------------------------------------- #
# _read_state / _write_state
# --------------------------------------------------------------------------- #

def test_read_state_missing(tmp_path):
    assert W._read_state(str(tmp_path / "missing.json")) == {
        "trace_groups": 0, "tool_calls": 0, "last_check": 0,
    }


def test_write_and_read_state(tmp_path):
    path = tmp_path / "state.json"
    state = {"trace_groups": 100, "tool_calls": 50, "last_check": 12345.0}
    W._write_state(str(path), state)
    assert json.loads(path.read_text()) == state
    assert W._read_state(str(path)) == state


def test_read_state_corrupt(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("not json")
    assert W._read_state(str(path)) == {
        "trace_groups": 0, "tool_calls": 0, "last_check": 0,
    }


def test_read_state_unreadable_path(tmp_path):
    # A directory cannot be opened as a state file; the helper must fall back.
    assert W._read_state(str(tmp_path)) == {
        "trace_groups": 0, "tool_calls": 0, "last_check": 0,
    }


def test_write_state_unwritable_path(tmp_path):
    # Writing to a directory fails; failure is deliberately non-fatal.
    W._write_state(str(tmp_path), {"trace_groups": 1})


# --------------------------------------------------------------------------- #
# _count_records (Neo4j boundary fully faked)
# --------------------------------------------------------------------------- #

class _FakeResult:
    def __init__(self, value):
        self.value = value

    def single(self):
        return {"c": self.value}


class _FakeSession:
    def __init__(self, counts):
        self.counts = iter(counts)
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, query):
        self.queries.append(query)
        return _FakeResult(next(self.counts))


class _FakeDriver:
    def __init__(self, counts, fail_query=False, fail_close=False):
        self.counts = counts
        self.fail_query = fail_query
        self.fail_close = fail_close
        self.sessions = []
        self.closed = False

    def session(self, database=None):
        self.database = database
        s = _FakeSession(self.counts)
        if self.fail_query:
            def fail(query):
                raise RuntimeError("query failed")
            s.run = fail
        self.sessions.append(s)
        return s

    def close(self):
        self.closed = True
        if self.fail_close:
            raise RuntimeError("close failed")


def _fake_neo_config(monkeypatch, driver, connect_error=None):
    neo_cfg = {"uri": "bolt://fake", "user": "neo", "password": "secret",
               "database": "assistx"}
    calls = []

    def connect(uri, user, password, database, retries=None):
        calls.append((uri, user, password, database, retries))
        return (None, connect_error) if connect_error else (driver, None)

    monkeypatch.setattr(W, "_get_neo4j_config", lambda cfg: neo_cfg)
    monkeypatch.setattr(W, "_connect", connect)
    return neo_cfg, calls


def test_count_records_success_and_closes_driver(monkeypatch):
    driver = _FakeDriver([12, 34], fail_close=True)
    neo_cfg, connect_calls = _fake_neo_config(monkeypatch, driver)
    cfg = Config(raw={})

    assert W._count_records(cfg) == (12, 34)
    assert connect_calls == [("bolt://fake", "neo", "secret", "assistx", 2)]
    assert driver.database == "assistx"
    assert driver.sessions[0].queries == [
        "MATCH (g:TraceGroup) RETURN count(g) AS c",
        "MATCH (tc:ToolCall) RETURN count(tc) AS c",
    ]
    assert driver.closed is True  # close() failure is swallowed


def test_count_records_connect_failure(monkeypatch):
    driver = _FakeDriver([1, 2])
    _fake_neo_config(monkeypatch, driver, connect_error="unreachable")
    assert W._count_records(Config(raw={})) == (-1, -1)
    assert driver.sessions == []


def test_count_records_query_failure_still_closes(monkeypatch):
    driver = _FakeDriver([1, 2], fail_query=True)
    _fake_neo_config(monkeypatch, driver)
    assert W._count_records(Config(raw={})) == (-1, -1)
    assert driver.closed is True


# --------------------------------------------------------------------------- #
# watch()
# --------------------------------------------------------------------------- #

def _state_file(cfg):
    return os.path.join(cfg.path("raw_dir"), "neo4j-watcher-state.json")


def _prefill_state(cfg, **overrides):
    state = {"trace_groups": 100, "tool_calls": 200, "last_check": 5.0}
    state.update(overrides)
    with open(_state_file(cfg), "w") as f:
        json.dump(state, f)
    return state


def test_watch_triggers_on_trace_group_growth(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    _prefill_state(cfg)  # 100 groups, 200 calls
    monkeypatch.setattr(W, "_count_records", lambda cfg: (115, 205))
    runs = []
    _install_loop_controls(monkeypatch, _fake_run(runs), clock=[2000.0])

    with pytest.raises(_StopWatch):
        W.watch(cfg, interval=7, min_new=10)

    assert runs == [(
        [sys.executable, "-m", "src.cli", "neo4j-traces", "--incremental"],
        {"cwd": os.path.dirname(os.path.dirname(os.path.abspath(W.__file__))),
         "check": True, "timeout": 300},
    )]
    assert json.loads(Path(_state_file(cfg)).read_text()) == {
        "trace_groups": 115, "tool_calls": 205, "last_check": 2000.0,
    }
    out = capsys.readouterr().out
    assert "+15 trace groups, +5 tool calls" in out
    assert "Extraction complete" in out


def test_watch_triggers_on_tool_call_growth_only(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    _prefill_state(cfg)
    monkeypatch.setattr(W, "_count_records", lambda cfg: (101, 220))
    runs = []
    _install_loop_controls(monkeypatch, _fake_run(runs), clock=[2001.0])

    with pytest.raises(_StopWatch):
        W.watch(cfg)

    assert len(runs) == 1
    assert json.loads(Path(_state_file(cfg)).read_text())["trace_groups"] == 101
    assert json.loads(Path(_state_file(cfg)).read_text())["tool_calls"] == 220


def test_watch_below_threshold_only_updates_last_check(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    original = _prefill_state(cfg)
    monkeypatch.setattr(W, "_count_records", lambda cfg: (105, 209))
    runs = []
    sleep_calls = _install_loop_controls(monkeypatch, _fake_run(runs), clock=[2002.0])

    with pytest.raises(_StopWatch):
        W.watch(cfg, interval=3)

    assert runs == []
    assert sleep_calls == [3]
    state = json.loads(Path(_state_file(cfg)).read_text())
    assert state == {**original, "last_check": 2002.0}


def test_watch_unreachable_retries_without_extracting(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    original = _prefill_state(cfg)
    counts = iter([(-1, -1), (105, 209)])  # second poll is back below threshold
    monkeypatch.setattr(W, "_count_records", lambda cfg: next(counts))
    runs = []
    sleep_calls = _install_loop_controls(
        monkeypatch, _fake_run(runs), clock=[2006.0], sleeps=2,
    )

    with pytest.raises(_StopWatch):
        W.watch(cfg, interval=9)

    assert runs == []
    assert sleep_calls == [9, 9]
    assert json.loads(Path(_state_file(cfg)).read_text()) == {
        **original, "last_check": 2006.0,
    }
    assert "Neo4j unreachable" in capsys.readouterr().out


@pytest.mark.parametrize("error,fragment", [
    (subprocess.TimeoutExpired(["cmd"], 300), "Extraction timed out"),
    (subprocess.CalledProcessError(1, ["cmd"]), "Extraction failed"),
])
def test_watch_extraction_error_still_advances_state(
    tmp_path, monkeypatch, capsys, error, fragment,
):
    cfg = _config(tmp_path)
    _prefill_state(cfg)
    monkeypatch.setattr(W, "_count_records", lambda cfg: (130, 200))
    runs = []
    _install_loop_controls(monkeypatch, _fake_run(runs, error=error), clock=[2003.0])

    with pytest.raises(_StopWatch):
        W.watch(cfg)

    assert len(runs) == 1
    assert fragment in capsys.readouterr().out
    assert json.loads(Path(_state_file(cfg)).read_text()) == {
        "trace_groups": 130, "tool_calls": 200, "last_check": 2003.0,
    }


def test_watch_recovers_from_count_error(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    _prefill_state(cfg)
    counts = iter([RuntimeError("boom"), (105, 209)])

    def flaky(cfg):
        value = next(counts)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(W, "_count_records", flaky)
    runs = []
    sleep_calls = _install_loop_controls(
        monkeypatch, _fake_run(runs), clock=[2005.0], sleeps=2,
    )

    with pytest.raises(_StopWatch):
        W.watch(cfg, interval=4)

    assert runs == []
    assert sleep_calls == [4, 4]
    assert "Error: boom; retrying" in capsys.readouterr().out
    assert json.loads(Path(_state_file(cfg)).read_text())["last_check"] == 2005.0


def test_watch_keyboard_interrupt_stops_cleanly(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path)
    _prefill_state(cfg)

    def interrupt(cfg):
        raise KeyboardInterrupt

    monkeypatch.setattr(W, "_count_records", interrupt)
    runs = []
    _install_loop_controls(monkeypatch, _fake_run(runs))

    W.watch(cfg)  # returns normally instead of raising _StopWatch

    assert runs == []
    assert "Stopped by user" in capsys.readouterr().out


def test_watch_starts_from_empty_state(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    assert not os.path.exists(_state_file(cfg))
    monkeypatch.setattr(W, "_count_records", lambda cfg: (10, 10))
    runs = []
    _install_loop_controls(monkeypatch, _fake_run(runs), clock=[10.0])

    with pytest.raises(_StopWatch):
        W.watch(cfg, min_new=10)

    assert len(runs) == 1  # 10 new groups meets the default threshold
    assert json.loads(Path(_state_file(cfg)).read_text()) == {
        "trace_groups": 10, "tool_calls": 10, "last_check": 10.0,
    }


# --------------------------------------------------------------------------- #
# main()
# --------------------------------------------------------------------------- #

def test_main_passes_cli_args(monkeypatch):
    cfg = object()
    calls = []
    monkeypatch.setattr("sys.argv", ["neo4j_watcher", "--interval", "15", "--min-new", "3"])
    monkeypatch.setattr(W, "load", lambda: cfg)
    monkeypatch.setattr(W, "watch", lambda c, **kw: calls.append((c, kw)))

    assert W.main() == 0
    assert calls == [(cfg, {"interval": 15, "min_new": 3})]


def test_main_defaults(monkeypatch):
    calls = []
    monkeypatch.setattr("sys.argv", ["neo4j_watcher"])
    monkeypatch.setattr(W, "load", lambda: Config(raw={}))
    monkeypatch.setattr(W, "watch", lambda c, **kw: calls.append(kw))

    assert W.main() == 0
    assert calls == [{"interval": 60, "min_new": 10}]
