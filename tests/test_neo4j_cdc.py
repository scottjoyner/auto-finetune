"""Hermetic tests for the pure/logic surface of src.neo4j_cdc.

No Neo4j server, driver package, network, filesystem or real clock is used.
Drivers and sessions are in-memory fakes and ``time.sleep`` is patched so the
two infinite streaming loops terminate deterministically. Nothing is written to
the project root, so these tests are safe to run offline and in parallel.
"""
from __future__ import annotations

import inspect

import pytest

from src import neo4j_cdc as CDC
from src.config import Config

_ENV_KEYS = (
    "NEO4J_TRACES_URI", "NEO4J_TRACES_DB", "NEO4J_TRACES_USER",
    "NEO4J_TRACES_PASSWORD", "NEO4J_PASSWORD",
)


# --- in-memory doubles ------------------------------------------------------

class _FakeResult(list):
    """A Neo4j result stand-in: iterable rows plus ``.single()``."""

    def __init__(self, rows=None, single=None):
        super().__init__(rows or [])
        self._single = single

    def single(self):
        if self._single is None:
            raise AssertionError("unexpected .single() call")
        return self._single


class _FakeSession:
    """Scripted session: rows for CDC queries, scalar counts for poll queries."""

    def __init__(self, *, rows=None, counts=None, errors=None):
        self.rows = list(rows or [])
        self.counts = list(counts or [])
        self.errors = list(errors or [])
        self.run_calls = []
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        self.exited += 1
        return False

    def run(self, query, **kwargs):
        idx = len(self.run_calls)
        self.run_calls.append((query, kwargs))
        if idx < len(self.errors) and self.errors[idx] is not None:
            raise self.errors[idx]
        if "count(g)" in query or "count(tc)" in query:
            value = self.counts[idx] if idx < len(self.counts) else 0
            return _FakeResult(single={"c": value})
        batch = self.rows[idx] if idx < len(self.rows) else []
        return _FakeResult(batch)


class _ProbeSession:
    """Session used by ``is_cdc_available``; succeeds or fails on demand."""

    def __init__(self, *, value=1, error=None):
        self.value = value
        self.error = error
        self.queries = []
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        self.exited += 1
        return False

    def run(self, query):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return _FakeResult(single={"id": self.value})


class _FakeDriver:
    def __init__(self, session=None, *, session_error=None, close_error=None):
        self.session_obj = session if session is not None else _FakeSession()
        self.session_error = session_error
        self.close_error = close_error
        self.session_calls = []
        self.close_calls = 0

    def session(self, database=None):
        self.session_calls.append(database)
        if self.session_error is not None:
            raise self.session_error
        return self.session_obj

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class _FakeClock:
    """Record every sleep and raise KeyboardInterrupt after N calls."""

    def __init__(self, interrupt_at=None):
        self.interrupt_at = interrupt_at
        self.calls = 0
        self.durations = []

    def sleep(self, seconds):
        self.durations.append(seconds)
        self.calls += 1
        if self.interrupt_at is not None and self.calls >= self.interrupt_at:
            raise KeyboardInterrupt


class _DateTimeLike:
    """A Neo4j DateTime-like value that only knows how to stringify itself."""

    def __str__(self):
        return "2026-11-29T00:00:00Z"


def _cdc(driver=None):
    """A CDC consumer with all connection details held in memory."""
    cfg = Config(raw={"sources": {"neo4j_traces": {
        "uri": "bolt://fake:7687", "database": "testdb",
        "user": "cfguser", "password": "cfgpw",
    }}})
    cdc = CDC.Neo4jCDC(cfg)
    cdc._driver = driver
    return cdc


# --- import surface / configuration (no connection, no I/O) ----------------

def test_import_surface():
    assert CDC.__name__ == "src.neo4j_cdc"
    assert callable(CDC.Neo4jCDC)
    assert callable(CDC.main)
    assert list(inspect.signature(CDC.main).parameters) == ["argv"]
    assert inspect.signature(CDC.main).parameters["argv"].default is None


def test_constructor_resolves_config_without_connecting(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    cfg = Config(raw={"sources": {"neo4j_traces": {
        "uri": "bolt://cfg:7687", "database": "cfgdb",
        "user": "cfguser", "password": "cfgpw",
    }}})
    cdc = CDC.Neo4jCDC(cfg)
    assert cdc.cfg is cfg
    assert cdc.neo_cfg == {
        "uri": "bolt://cfg:7687", "database": "cfgdb",
        "user": "cfguser", "password": "cfgpw",
    }
    assert cdc._driver is None
    assert cdc._last_change_id is None


def test_constructor_env_overrides_empty_config(monkeypatch):
    monkeypatch.setenv("NEO4J_TRACES_URI", "bolt://env:7687")
    monkeypatch.setenv("NEO4J_TRACES_DB", "envdb")
    monkeypatch.setenv("NEO4J_TRACES_USER", "envuser")
    monkeypatch.setenv("NEO4J_TRACES_PASSWORD", "envpw")
    assert CDC.Neo4jCDC(Config(raw={})).neo_cfg == {
        "uri": "bolt://env:7687", "database": "envdb",
        "user": "envuser", "password": "envpw",
    }


def test_constructor_defaults(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    neo = CDC.Neo4jCDC(Config(raw={})).neo_cfg
    assert neo == {
        "uri": "bolt://100.64.43.123:7688", "database": "assistx",
        "user": "neo4j", "password": None,
    }


# --- connect() --------------------------------------------------------------

def test_connect_success_passes_configured_args_and_retries(monkeypatch):
    calls = []
    driver = _FakeDriver()

    def fake_connect(*args, **kwargs):
        calls.append((args, kwargs))
        return driver, None

    monkeypatch.setattr(CDC, "_connect", fake_connect)
    cdc = _cdc()
    assert cdc.connect() is True
    assert cdc._driver is driver
    assert calls == [(
        ("bolt://fake:7687", "cfguser", "cfgpw", "testdb"), {"retries": 3},
    )]


def test_connect_failure_keeps_driver_unset(monkeypatch):
    monkeypatch.setattr(CDC, "_connect", lambda *a, **kw: (None, "no server"))
    cdc = _cdc()
    assert cdc.connect() is False
    assert cdc._driver is None


# --- is_cdc_available() -----------------------------------------------------

def test_is_cdc_available_false_without_driver():
    assert _cdc().is_cdc_available() is False


def test_is_cdc_available_true_and_uses_configured_database(monkeypatch):
    session = _ProbeSession(value=7)
    driver = _FakeDriver(session)
    assert _cdc(driver).is_cdc_available() is True
    assert driver.session_calls == ["testdb"]
    assert session.queries == ["CALL dbms.cdc.current() YIELD id RETURN id LIMIT 1"]
    assert (session.entered, session.exited) == (1, 1)


def test_is_cdc_available_false_when_probe_fails(monkeypatch):
    session = _ProbeSession(error=RuntimeError("cdc disabled"))
    assert _cdc(_FakeDriver(session)).is_cdc_available() is False
    assert session.exited == 1  # context manager still cleaned up


def test_is_cdc_available_false_when_session_cannot_open(monkeypatch):
    driver = _FakeDriver(_ProbeSession(), session_error=OSError("down"))
    assert _cdc(driver).is_cdc_available() is False


# --- stream_changes() dispatch ---------------------------------------------

def test_stream_changes_uses_cdc_when_available(monkeypatch, capsys):
    cdc = _cdc()
    calls = []
    callback = lambda change: None
    monkeypatch.setattr(cdc, "is_cdc_available", lambda: True)
    monkeypatch.setattr(cdc, "_stream_cdc", lambda cb: calls.append(("cdc", cb)))
    monkeypatch.setattr(cdc, "_poll_changes",
                        lambda cb, interval: calls.append(("poll", cb, interval)))

    cdc.stream_changes(callback, poll_interval=9.0)
    assert calls == [("cdc", callback)]
    assert "CDC available; using real-time streaming" in capsys.readouterr().out


def test_stream_changes_falls_back_to_polling(monkeypatch, capsys):
    cdc = _cdc()
    calls = []
    callback = lambda change: None
    monkeypatch.setattr(cdc, "is_cdc_available", lambda: False)
    monkeypatch.setattr(cdc, "_stream_cdc", lambda cb: calls.append(("cdc", cb)))
    monkeypatch.setattr(cdc, "_poll_changes",
                        lambda cb, interval: calls.append(("poll", cb, interval)))

    cdc.stream_changes(callback, poll_interval=9.0)
    assert calls == [("poll", callback, 9.0)]
    assert "CDC not available; falling back to polling" in capsys.readouterr().out


# --- _stream_cdc(): change-record transformation ---------------------------

def test_stream_cdc_transforms_changes_and_advances_cursor(monkeypatch, capsys):
    batch = [
        {"id": 10, "event": "CREATE", "metadata": {"ts": _DateTimeLike(), "n": 1}},
        {"id": 11, "event": "DELETE", "metadata": None},
    ]
    session = _FakeSession(rows=[batch])
    driver = _FakeDriver(session)
    cdc = _cdc(driver)
    clock = _FakeClock(interrupt_at=1)
    monkeypatch.setattr(CDC, "time", clock)

    seen = []
    cdc._stream_cdc(seen.append)

    assert seen == [
        {"id": 10, "event": "CREATE",
         "metadata": {"ts": "2026-11-29T00:00:00Z", "n": 1}},
        {"id": 11, "event": "DELETE", "metadata": None},
    ]
    assert cdc._last_change_id == 11
    assert len(session.run_calls) == 2
    assert all("dbms.cdc.query" in q for q, _ in session.run_calls)
    assert [kwargs for _, kwargs in session.run_calls] == [
        {"fromId": None}, {"fromId": 11},
    ]
    assert (session.entered, session.exited) == (1, 1)
    assert driver.session_calls == ["testdb"]
    assert clock.durations == [1]
    assert driver.close_calls == 1
    assert "Stopped by user" in capsys.readouterr().out


def test_stream_cdc_existing_cursor_is_passed_to_first_query(monkeypatch):
    session = _FakeSession(rows=[[{"id": "c2", "event": "UPDATE", "metadata": {}}]])
    cdc = _cdc(_FakeDriver(session))
    cdc._last_change_id = "c1"
    monkeypatch.setattr(CDC, "time", _FakeClock(interrupt_at=1))

    seen = []
    cdc._stream_cdc(seen.append)

    assert seen == [{"id": "c2", "event": "UPDATE", "metadata": {}}]
    assert cdc._last_change_id == "c2"
    assert [kwargs for _, kwargs in session.run_calls] == [
        {"fromId": "c1"}, {"fromId": "c2"},
    ]


def test_stream_cdc_retries_after_query_error_then_stops(monkeypatch, capsys):
    session = _FakeSession(errors=[RuntimeError("boom")])
    driver = _FakeDriver(session)
    cdc = _cdc(driver)
    clock = _FakeClock(interrupt_at=2)
    monkeypatch.setattr(CDC, "time", clock)

    seen = []
    cdc._stream_cdc(seen.append)

    assert seen == []
    assert clock.durations == [5, 1]
    assert "Error: boom; retrying in 5s" in capsys.readouterr().out
    assert driver.close_calls == 1


def test_stream_cdc_closes_driver_when_session_cannot_open(monkeypatch):
    driver = _FakeDriver(session_error=OSError("connection lost"))
    cdc = _cdc(driver)
    monkeypatch.setattr(CDC, "time", _FakeClock(interrupt_at=1))

    with pytest.raises(OSError):
        cdc._stream_cdc(lambda change: None)
    assert driver.close_calls == 1


# --- _poll_changes(): count-delta payload ----------------------------------

def test_poll_changes_emits_deltas_on_first_poll(monkeypatch):
    session = _FakeSession(counts=[3, 5])
    driver = _FakeDriver(session)
    cdc = _cdc(driver)
    clock = _FakeClock(interrupt_at=1)
    monkeypatch.setattr(CDC, "time", clock)

    seen = []
    cdc._poll_changes(seen.append, poll_interval=2.5)

    assert seen == [{
        "type": "new_records", "new_trace_groups": 3, "new_tool_calls": 5,
        "total_trace_groups": 3, "total_tool_calls": 5,
    }]
    assert [q for q, _ in session.run_calls] == [
        "MATCH (g:TraceGroup) RETURN count(g) AS c",
        "MATCH (tc:ToolCall) RETURN count(tc) AS c",
    ]
    assert driver.session_calls == ["testdb"]
    assert clock.durations == [2.5]
    assert driver.close_calls == 1


def test_poll_changes_silent_when_counts_are_unchanged(monkeypatch):
    session = _FakeSession(counts=[3, 5, 3, 5])
    cdc = _cdc(_FakeDriver(session))
    monkeypatch.setattr(CDC, "time", _FakeClock(interrupt_at=2))

    seen = []
    cdc._poll_changes(seen.append, poll_interval=1.0)

    assert len(seen) == 1
    assert seen[0]["new_trace_groups"] == 3
    assert seen[0]["new_tool_calls"] == 5


def test_poll_changes_reports_only_the_counter_that_grew(monkeypatch):
    session = _FakeSession(counts=[3, 5, 3, 6])
    cdc = _cdc(_FakeDriver(session))
    monkeypatch.setattr(CDC, "time", _FakeClock(interrupt_at=2))

    seen = []
    cdc._poll_changes(seen.append, poll_interval=1.0)

    assert seen == [
        {"type": "new_records", "new_trace_groups": 3, "new_tool_calls": 5,
         "total_trace_groups": 3, "total_tool_calls": 5},
        {"type": "new_records", "new_trace_groups": 0, "new_tool_calls": 1,
         "total_trace_groups": 3, "total_tool_calls": 6},
    ]


def test_poll_changes_swallows_query_error_and_keeps_polling(monkeypatch, capsys):
    session = _FakeSession(
        counts=[0, 2, 4], errors=[RuntimeError("db down"), None, None, None],
    )
    driver = _FakeDriver(session)
    cdc = _cdc(driver)
    clock = _FakeClock(interrupt_at=2)
    monkeypatch.setattr(CDC, "time", clock)

    seen = []
    cdc._poll_changes(seen.append, poll_interval=0.25)

    assert seen == [{
        "type": "new_records", "new_trace_groups": 2, "new_tool_calls": 4,
        "total_trace_groups": 2, "total_tool_calls": 4,
    }]
    assert clock.durations == [0.25, 0.25]
    assert "Poll error: db down" in capsys.readouterr().out
    assert driver.close_calls == 1


# --- close() ----------------------------------------------------------------

def test_close_without_driver_is_a_noop():
    cdc = _cdc()
    cdc.close()
    assert cdc._driver is None


def test_close_clears_driver_after_success():
    driver = _FakeDriver()
    cdc = _cdc(driver)
    cdc.close()
    assert driver.close_calls == 1
    assert cdc._driver is None


def test_close_swallows_driver_close_errors():
    driver = _FakeDriver(close_error=RuntimeError("already closed"))
    cdc = _cdc(driver)
    cdc.close()
    assert driver.close_calls == 1
    assert cdc._driver is None


# --- main() -----------------------------------------------------------------

def test_main_parses_interval_and_dispatches_without_a_real_driver(monkeypatch, capsys):
    cfg = Config(raw={})
    calls = []

    class StubCDC:
        def __init__(self, got_cfg):
            calls.append(("init", got_cfg))

        def connect(self):
            calls.append(("connect",))
            return True

        def is_cdc_available(self):
            calls.append(("available",))
            return True

        def stream_changes(self, callback, poll_interval=None):
            calls.append(("stream", poll_interval))
            callback({"id": 1})

    monkeypatch.setattr(CDC, "load", lambda: cfg)
    monkeypatch.setattr(CDC, "Neo4jCDC", StubCDC)

    assert CDC.main(["--interval=2.5"]) == 0
    assert calls == [
        ("init", cfg), ("connect",), ("available",), ("stream", 2.5),
    ]
    out = capsys.readouterr().out
    assert "CDC available: True" in out
    assert "Change detected: {'id': 1}" in out


def test_main_returns_one_when_connect_fails(monkeypatch, capsys):
    class StubCDC:
        def __init__(self, cfg):
            pass

        def connect(self):
            return False

        def is_cdc_available(self):
            raise AssertionError("must not probe a failed connection")

        def stream_changes(self, *args, **kwargs):
            raise AssertionError("must not stream after a failed connection")

    monkeypatch.setattr(CDC, "load", lambda: Config(raw={}))
    monkeypatch.setattr(CDC, "Neo4jCDC", StubCDC)

    assert CDC.main([]) == 1
    assert "Failed to connect to Neo4j" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["poll", "stream"])
def test_main_accepts_both_modes_but_defers_to_cdc_probe(monkeypatch, mode):
    """``--mode`` is parsed but the instance decides the path via its probe."""
    calls = []

    class StubCDC:
        def __init__(self, cfg):
            pass

        def connect(self):
            return True

        def is_cdc_available(self):
            calls.append("probe")
            return mode == "stream"

        def stream_changes(self, callback, poll_interval=None):
            calls.append(("stream", poll_interval))

    monkeypatch.setattr(CDC, "load", lambda: Config(raw={}))
    monkeypatch.setattr(CDC, "Neo4jCDC", StubCDC)

    assert CDC.main([f"--mode={mode}"]) == 0
    assert calls == ["probe", ("stream", 5.0)]  # documented default interval


def test_main_rejects_unknown_mode(monkeypatch):
    monkeypatch.setattr(CDC, "load", lambda: Config(raw={}))
    with pytest.raises(SystemExit) as exc:
        CDC.main(["--mode=bogus"])
    assert exc.value.code == 2
