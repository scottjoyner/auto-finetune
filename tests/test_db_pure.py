"""Hermetic tests for the helper/query contracts in src.db.

Nothing here opens a real database, touches the filesystem, reads a clock, or
uses the network. Construction is driven through tiny stand-ins for ``apsw``
and ``os.path``, and every query method is exercised against a recording,
in-memory connection. This covers the validation, exponential-probing,
SQL-shaping and error-swallowing branches that tests/test_db.py (which builds
a real SQLite file via ``make_opencode_db``) does not reach.
"""
from __future__ import annotations

import re
import types

import pytest

from src import db as DB
from src.db import CorruptDB


class Boom(Exception):
    """Stand-in for apsw.CorruptError; db.py deliberately catches Exception."""


class _FakePath:
    def __init__(self, *, expanded=None, exists=True):
        self._expanded = expanded
        self._exists = exists
        self.expanduser_calls = []
        self.exists_calls = []

    def expanduser(self, path):
        self.expanduser_calls.append(path)
        return self._expanded if self._expanded is not None else path

    def exists(self, path):
        self.exists_calls.append(path)
        return self._exists


class _FakeApsw:
    SQLITE_OPEN_READONLY = object()  # sentinel; asserted by identity

    def __init__(self, connection, error=None):
        self.connection = connection
        self.error = error
        self.calls = []

    def Connection(self, path, flags=0):
        self.calls.append((path, flags))
        if self.error is not None:
            raise self.error
        return self.connection


class _Cursor:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


_ROWID_QUERY = re.compile(r"^SELECT (?P<cols>.+) FROM (?P<table>\S+) WHERE rowid=\?$")


class _FakeConnection:
    """Records SQL and answers the exact query shapes db.py emits."""

    def __init__(self, *, rows=None, tables=(), max_rowid=None, count=None,
                 fail_on=None, row_override=None):
        self.rows = dict(rows or {})  # rowid -> tuple of column values
        self.tables = set(tables)
        self.max_rowid = max_rowid  # value, None (SQL NULL), or an exception
        self.count = count  # value, None, or an exception
        self.fail_on = fail_on  # callable(sql, params) -> bool
        self.row_override = row_override  # callable(sql, params) -> row
        self.calls = []
        self.pragmas = []
        self.closed = False

    def execute(self, sql, params=()):
        params = tuple(params)
        self.calls.append((sql, params))
        if self.fail_on and self.fail_on(sql, params):
            raise Boom(sql)
        if self.row_override is not None:
            return _Cursor(self.row_override(sql, params))
        if sql.startswith("PRAGMA "):
            self.pragmas.append(sql)
            return _Cursor(None)
        if sql.startswith("SELECT name FROM sqlite_master"):
            name = params[0]
            return _Cursor((name,) if name in self.tables else None)
        if sql.startswith("SELECT MAX(rowid) FROM"):
            if isinstance(self.max_rowid, BaseException):
                raise self.max_rowid
            return _Cursor(None if self.max_rowid is None else (self.max_rowid,))
        if sql.startswith("SELECT COUNT(*) FROM"):
            if isinstance(self.count, BaseException):
                raise self.count
            return _Cursor((0 if self.count is None else self.count,))
        match = _ROWID_QUERY.match(sql)
        if match:
            rowid = params[0]
            if match.group("cols") == "1":  # _probe_max_rowid's existence check
                return _Cursor((1,) if rowid in self.rows else None)
            if rowid not in self.rows:
                return _Cursor(None)
            if match.group("cols") == "rowid":  # iter_rows(count_only=True)
                return _Cursor((rowid,))
            return _Cursor(self.rows[rowid])
        raise AssertionError(f"unexpected SQL: {sql!r}")

    def close(self):
        self.closed = True


@pytest.fixture
def fake_env(monkeypatch):
    """Replace db.os / db.apsw with controllable in-memory stand-ins."""
    def _install(*, expanded=None, exists=True, connection=None, connect_error=None):
        fake_path = _FakePath(expanded=expanded, exists=exists)
        fake_apsw = _FakeApsw(connection or _FakeConnection(), connect_error)
        monkeypatch.setattr(DB, "os", types.SimpleNamespace(path=fake_path))
        monkeypatch.setattr(DB, "apsw", fake_apsw)
        return fake_path, fake_apsw

    return _install


def _bare(conn):
    """A CorruptDB with no constructor I/O, for query-method tests."""
    obj = CorruptDB.__new__(CorruptDB)
    obj.path = "/fake.db"
    obj._con = conn
    return obj


# --------------------------------------------------------------------------- #
# __init__ -- validation, path expansion, open failure
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("bad", ["", None, 0, 1, b"path", ["path"]])
def test_constructor_rejects_non_path_values(fake_env, bad):
    fake_path, fake_apsw = fake_env()
    with pytest.raises(ValueError, match="path must be a non-empty string"):
        CorruptDB(bad)
    assert fake_path.expanduser_calls == []
    assert fake_apsw.calls == []


def test_constructor_expands_user_and_sets_pragmas(fake_env):
    fake_path, fake_apsw = fake_env(expanded="/expanded/opencode.db")
    db = CorruptDB("~/opencode.db")
    assert db.path == "/expanded/opencode.db"
    assert fake_path.expanduser_calls == ["~/opencode.db"]
    assert fake_path.exists_calls == ["/expanded/opencode.db"]
    assert fake_apsw.calls == [
        ("/expanded/opencode.db", fake_apsw.SQLITE_OPEN_READONLY),
    ]
    assert fake_apsw.connection.pragmas == [
        "PRAGMA writable_schema=ON",
        "PRAGMA busy_timeout=60000",
    ]


def test_constructor_missing_file_raises_before_opening(fake_env):
    fake_path, fake_apsw = fake_env(expanded="/gone.db", exists=False)
    with pytest.raises(FileNotFoundError, match="database not found: /gone.db"):
        CorruptDB("~/gone.db")
    assert fake_path.exists_calls == ["/gone.db"]
    assert fake_apsw.calls == []


def test_constructor_wraps_open_failure_and_keeps_cause(fake_env):
    cause = Boom("disk image is malformed")
    _, fake_apsw = fake_env(connect_error=cause)
    with pytest.raises(RuntimeError, match="cannot open database: disk image is malformed") as exc:
        CorruptDB("/fake.db")
    assert exc.value.__cause__ is cause
    assert fake_apsw.calls == [("/fake.db", fake_apsw.SQLITE_OPEN_READONLY)]
    assert fake_apsw.connection.pragmas == []


# --------------------------------------------------------------------------- #
# execute / table_exists -- thin SQL wrappers
# --------------------------------------------------------------------------- #

def test_execute_returns_the_connection_cursor_and_forwards_params():
    conn = _FakeConnection(rows={1: ("x",)})
    db = _bare(conn)
    assert db.execute("SELECT v FROM t WHERE rowid=?", (1,)).fetchone() == ("x",)
    assert conn.calls[-1] == ("SELECT v FROM t WHERE rowid=?", (1,))


def test_table_exists_reports_presence_with_parameterized_sql():
    conn = _FakeConnection(tables={"session"})
    db = _bare(conn)
    assert db.table_exists("session") is True
    assert db.table_exists("missing") is False
    assert conn.calls[0] == (
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        ("session",),
    )


@pytest.mark.parametrize("name", ["t' OR 1=1 --", "", "a\nb"])
def test_table_exists_never_interpolates_the_name(name):
    conn = _FakeConnection()
    db = _bare(conn)
    assert db.table_exists(name) is False
    assert len({sql for sql, _ in conn.calls}) == 1
    assert [params for _, params in conn.calls] == [(name,)]


def test_table_exists_does_not_swallow_connection_errors():
    conn = _FakeConnection(fail_on=lambda sql, _: "sqlite_master" in sql)
    with pytest.raises(Boom):
        _bare(conn).table_exists("session")


# --------------------------------------------------------------------------- #
# max_rowid / count -- scalar helpers
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value, expected", [(7, 7), (0, 0), (None, 0)])
def test_max_rowid_normalizes_null_and_zero(value, expected):
    conn = _FakeConnection(max_rowid=value)
    assert _bare(conn).max_rowid("t") == expected
    assert conn.calls == [("SELECT MAX(rowid) FROM t", ())]


def test_max_rowid_swallows_corruption_errors():
    conn = _FakeConnection(max_rowid=Boom("bad page"))
    assert _bare(conn).max_rowid("t") == 0


def test_count_uses_count_star_when_healthy():
    conn = _FakeConnection(count=4, max_rowid=4, rows={1: (), 2: (), 3: (), 4: ()})
    assert _bare(conn).count("t") == 4
    assert conn.calls == [("SELECT COUNT(*) FROM t", ())]


def test_count_falls_back_to_resilient_rowid_walk_when_count_aborts():
    conn = _FakeConnection(
        count=Boom("corrupt page"), max_rowid=5,
        rows={1: ("a",), 3: ("c",), 5: ("e",)},
    )
    assert _bare(conn).count("t") == 3
    sqls = [sql for sql, _ in conn.calls]
    assert sqls == [
        "SELECT COUNT(*) FROM t",
        "SELECT MAX(rowid) FROM t",
        *["SELECT rowid FROM t WHERE rowid=?"] * 5,
    ]
    assert [params for _, params in conn.calls[2:]] == [
        (1,), (2,), (3,), (4,), (5,),
    ]


def test_count_fallback_survives_count_and_max_rowid_errors(monkeypatch):
    conn = _FakeConnection(count=Boom(), max_rowid=Boom(), rows={1: ("a",), 2: ("b",)})
    db = _bare(conn)
    monkeypatch.setattr(db, "_probe_max_rowid", lambda table: 2)
    assert db.count("t") == 2


# --------------------------------------------------------------------------- #
# _probe_max_rowid -- exponential ceiling search
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("hint, expected", [(0, 1024), (7, 1024), (-5, 1024), (4096, 4096)])
def test_probe_floor_is_1024(hint, expected):
    conn = _FakeConnection(rows={})  # no rows anywhere: first window is empty
    assert _bare(conn)._probe_max_rowid("t", hint) == expected
    assert {sql for sql, _ in conn.calls} == {"SELECT 1 FROM t WHERE rowid=?"}
    assert conn.calls[0] == ("SELECT 1 FROM t WHERE rowid=?", (expected,))


def test_probe_grows_ceiling_until_an_empty_window():
    # A row in [1024, 2048] forces one doubling; [2048, 4096] is empty.
    conn = _FakeConnection(rows={1500: ("x",)})
    assert _bare(conn)._probe_max_rowid("t") == 2048
    params = [p[0] for _, p in conn.calls]
    assert params[0] == 1024
    assert 2048 in params  # probing restarted at the new ceiling
    assert max(params) <= 4096


def test_probe_strides_large_windows():
    # ceiling 32768 -> hi 65536 -> step = (hi - lo) // 4096 == 8.
    conn = _FakeConnection(rows={32768 + 8 * 100: ("x",)})
    assert _bare(conn)._probe_max_rowid("t", 32768) == 65536
    first_window = [p[0] for _, p in conn.calls[:3]]
    assert first_window == [32768, 32776, 32784]
    all_params = {p[0] for _, p in conn.calls}
    assert 32768 + 8 * 100 in all_params  # the strided probe finds the row
    assert 65536 in all_params  # next window starts at the doubled ceiling


def test_probe_skips_corrupt_pages_but_keeps_searching():
    conn = _FakeConnection(
        rows={2049: ("x",)},
        fail_on=lambda sql, params: bool(params) and params[0] % 2 == 0,
    )
    assert _bare(conn)._probe_max_rowid("t", 2048) == 4096


def test_probe_ignores_errors_when_every_probe_fails():
    conn = _FakeConnection(fail_on=lambda sql, params: bool(params))
    assert _bare(conn)._probe_max_rowid("t", 2048) == 2048


def test_probe_is_capped_near_17_billion_rowids():
    conn = _FakeConnection(row_override=lambda sql, params: (1,))  # every window has rows
    assert _bare(conn)._probe_max_rowid("t") == 1 << 34
    assert conn.calls[0] == ("SELECT 1 FROM t WHERE rowid=?", (1024,))


# --------------------------------------------------------------------------- #
# iter_rows -- row-at-a-time resilient walk
# --------------------------------------------------------------------------- #

def test_iter_rows_selects_requested_columns_in_order():
    conn = _FakeConnection(rows={1: ("p0", "s1"), 2: ("p1", "s1")}, max_rowid=2)
    assert list(_bare(conn).iter_rows("part", ("id", "session_id"))) == [
        ("p0", "s1"), ("p1", "s1"),
    ]
    assert conn.calls == [
        ("SELECT MAX(rowid) FROM part", ()),
        ("SELECT id, session_id FROM part WHERE rowid=?", (1,)),
        ("SELECT id, session_id FROM part WHERE rowid=?", (2,)),
    ]


def test_iter_rows_skips_missing_and_corrupt_rowids():
    conn = _FakeConnection(
        rows={2: ("b",), 4: ("d",)}, max_rowid=5,
        fail_on=lambda sql, params: bool(params) and params[0] == 3,
    )
    assert list(_bare(conn).iter_rows("t", ("v",))) == [("b",), ("d",)]


def test_iter_rows_count_only_yields_rowids_not_values():
    conn = _FakeConnection(rows={1: ("ignored",), 2: ("ignored",)}, max_rowid=2)
    assert list(_bare(conn).iter_rows("t", ("id",), count_only=True)) == [1, 2]
    assert ("SELECT rowid FROM t WHERE rowid=?", (1,)) in conn.calls


@pytest.mark.parametrize("where_rowid_in", [False, True])
def test_where_rowid_in_flag_is_currently_inert(where_rowid_in):
    conn = _FakeConnection(rows={1: ("a",)}, max_rowid=1)
    assert list(_bare(conn).iter_rows(
        "t", ("v",), where_rowid_in=where_rowid_in,
    )) == [("a",)]
    assert conn.calls[1] == ("SELECT v FROM t WHERE rowid=?", (1,))


def test_iter_rows_falls_back_to_probe_when_max_rowid_is_zero(monkeypatch):
    conn = _FakeConnection(rows={5: ("e",)})
    db = _bare(conn)
    probes = []
    monkeypatch.setattr(db, "max_rowid", lambda table: 0)
    monkeypatch.setattr(db, "_probe_max_rowid", lambda table: probes.append(table) or 5)
    assert list(db.iter_rows("t", ("v",))) == [("e",)]
    assert probes == ["t"]
    assert conn.calls == [
        ("SELECT v FROM t WHERE rowid=?", (r,)) for r in range(1, 6)
    ]


def test_iter_rows_stops_when_probe_cannot_find_a_ceiling(monkeypatch):
    conn = _FakeConnection()
    db = _bare(conn)
    monkeypatch.setattr(db, "max_rowid", lambda table: 0)
    monkeypatch.setattr(db, "_probe_max_rowid", lambda table: 0)
    assert list(db.iter_rows("t", ("v",))) == []
    assert conn.calls == []


def test_iter_rows_uses_the_probed_ceiling_as_upper_bound(monkeypatch):
    conn = _FakeConnection(rows={1500: ("x",)})
    db = _bare(conn)
    monkeypatch.setattr(db, "max_rowid", lambda table: 0)
    assert list(db.iter_rows("t", ("v",))) == [("x",)]
    row_probes = [p for sql, p in conn.calls
                  if "rowid=?" in sql and not sql.startswith("SELECT 1")]
    assert row_probes[-1] == (2048,)  # probe grew 1024 -> 2048, then walked to it


# --------------------------------------------------------------------------- #
# close -- best effort
# --------------------------------------------------------------------------- #

def test_close_delegates_to_the_connection_once():
    conn = _FakeConnection()
    db = _bare(conn)
    db.close()
    assert conn.closed is True


def test_close_is_silent_when_connection_has_no_close():
    db = _bare(object())
    db.close()  # AttributeError is swallowed
