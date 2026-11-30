"""Hermetic coverage for ``extract_opencode.main`` (the ``cli extract`` entrypoint).

No SQLite file, network or GPU is touched: every filesystem call is routed
through a fake ``os`` object and both extraction helpers are replaced with
recording stubs. ``TMPDIR`` is redirected to pytest's scratch dir so anything
that does reach ``tempfile`` lands there rather than in /tmp.
"""
from __future__ import annotations

import os as _os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import src.cli as cli
from src import extract_opencode as E
from src.config import Config

MAIN = "/data/main.db"
NAS = "/data/nas.db"
DERIVED = "/data/derived.db"
MISSING = "/data/missing.db"
DISABLED = "/data/disabled.db"
SECOND_NAS = "/data/nas2.db"


class _FakePath:
    """Pure path helpers; existence queries answered from an in-memory set."""

    def __init__(self):
        self._existing: set[str] = set()

    def exists(self, p):
        return p in self._existing

    def isdir(self, p):
        return p in self._existing

    def isfile(self, p):
        return p in self._existing

    def join(self, *parts):
        return _os.path.join(*parts)

    def basename(self, p):
        return _os.path.basename(p)

    def expanduser(self, p):
        return _os.path.expanduser(p)


class FakeOS:
    """Stand-in for the ``os`` module used by extract_opencode."""

    def __init__(self):
        self.path = _FakePath()
        self._listings: dict[str, list[str]] = {}

        def _makedirs(p, exist_ok=False):
            self.path._existing.add(p)

        self.makedirs = MagicMock(side_effect=_makedirs)
        self.listdir = MagicMock(side_effect=lambda p: list(self._listings.get(p, [])))
        self.remove = MagicMock()
        self.rmdir = MagicMock()

    def existing(self, *paths):
        self.path._existing.update(paths)

    def listing(self, path, names):
        self._listings[path] = names


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Install the mocked-IO environment and return the call recorder."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    fake_os = FakeOS()
    extract_calls: list[tuple] = []
    filtered_calls: list[tuple] = []
    counts = {MAIN: 3, NAS: 5, DERIVED: 7, SECOND_NAS: 11}
    kept = {MAIN: 2, NAS: 4}

    def fake_extract(cfg, db_path, out_dir, progress_every=10):
        extract_calls.append((db_path, out_dir))
        return counts.get(db_path, 1)

    def fake_filtered(cfg, db_path, out_dir, project):
        filtered_calls.append((db_path, out_dir, project))
        return kept.get(db_path, 0)

    write = MagicMock()
    monkeypatch.setattr(E, "os", fake_os)
    monkeypatch.setattr(E, "extract_db", fake_extract)
    monkeypatch.setattr(E, "_extract_db_filtered", fake_filtered)
    monkeypatch.setattr(E, "atomic_write_json", write)
    return SimpleNamespace(
        os=fake_os,
        raw=str(tmp_path / "raw"),
        extract_calls=extract_calls,
        filtered_calls=filtered_calls,
        counts=counts,
        kept=kept,
        write=write,
    )


def cfg_for(env, db_path="", extra_dbs=None):
    return Config({
        "paths": {"raw_dir": env.raw},
        "sources": {"opencode": {
            "db_path": db_path,
            "extra_dbs": extra_dbs if extra_dbs is not None else [],
        }},
    })


def test_main_all_mode_extracts_main_and_enabled_extras(env, capsys):
    env.os.existing(MAIN, NAS, DERIVED, DISABLED)
    extras = [
        {"label": "nas", "path": NAS, "enabled": True},
        {"label": "disabled", "path": DISABLED, "enabled": False},
        {"label": "missing", "path": MISSING, "enabled": True},
        {"path": DERIVED, "enabled": True},  # label derived from basename
    ]

    assert E.main(cfg_for(env, MAIN, extras)) == 15  # 3 + 5 + 7
    assert env.extract_calls == [
        (MAIN, _os.path.join(env.raw, "ssd")),
        (NAS, _os.path.join(env.raw, "nas")),
        (DERIVED, _os.path.join(env.raw, "derived")),
    ]
    assert env.filtered_calls == []
    made = [c.args[0] for c in env.os.makedirs.call_args_list]
    assert _os.path.join(env.raw, "ssd") in made
    assert _os.path.join(env.raw, "nas") in made
    assert _os.path.join(env.raw, "derived") in made
    assert _os.path.join(env.raw, "disabled") not in made
    assert _os.path.join(env.raw, "missing") not in made
    assert "TOTAL sessions written: 15" in capsys.readouterr().out


def test_main_all_mode_without_main_db_still_extracts_extras(env):
    env.os.existing(NAS)
    extras = [{"label": "nas", "path": NAS, "enabled": True}]

    assert E.main(cfg_for(env, "", extras)) == 5
    assert env.extract_calls == [(NAS, _os.path.join(env.raw, "nas"))]


def test_main_label_ssd_extracts_main_db_only(env, capsys):
    env.os.existing(MAIN, NAS)
    extras = [{"label": "ssd", "path": NAS, "enabled": True}]

    assert E.main(cfg_for(env, MAIN, extras), label="ssd") == 3
    assert env.extract_calls == [(MAIN, _os.path.join(env.raw, "ssd"))]


def test_main_label_ssd_with_missing_main_db_returns_zero(env):
    # MAIN is deliberately absent from the fake filesystem.
    assert E.main(cfg_for(env, MAIN), label="ssd") == 0
    assert env.extract_calls == []


def test_main_label_extra_extracts_matching_db_and_stops(env):
    env.os.existing(NAS, SECOND_NAS)
    extras = [
        {"label": "other", "path": SECOND_NAS, "enabled": True},
        {"label": "nas", "path": NAS, "enabled": True},
        {"label": "nas", "path": SECOND_NAS, "enabled": True},  # must not be reached
    ]

    assert E.main(cfg_for(env, "", extras), label="nas") == 5
    assert env.extract_calls == [(NAS, _os.path.join(env.raw, "nas"))]


def test_main_label_extra_with_missing_path_returns_zero(env):
    env.os.existing(SECOND_NAS)
    extras = [
        {"label": "nas", "path": MISSING, "enabled": True},
        {"label": "nas", "path": SECOND_NAS, "enabled": True},  # break prevents this
    ]

    assert E.main(cfg_for(env, "", extras), label="nas") == 0
    assert env.extract_calls == []


def test_main_label_unknown_creates_out_dir_but_extracts_nothing(env):
    assert E.main(cfg_for(env, MAIN), label="ghost") == 0
    assert env.extract_calls == []
    assert _os.path.join(env.raw, "ghost") in [
        c.args[0] for c in env.os.makedirs.call_args_list
    ]


def test_main_project_mode_filters_all_dbs_and_reports(env, capsys):
    env.os.existing(MAIN, NAS, DISABLED)
    out = _os.path.join(env.raw, "opencode-work")
    env.os.listing(out, ["a.json", "b.json"])
    extras = [
        {"label": "nas", "path": NAS, "enabled": True},
        {"label": "disabled", "path": DISABLED, "enabled": False},
        {"label": "missing", "path": MISSING, "enabled": True},
    ]

    assert E.main(cfg_for(env, MAIN, extras), project="work") == 6  # 2 + 4 kept
    assert env.filtered_calls == [
        (MAIN, out, "work"),
        (NAS, out, "work"),
    ]
    assert env.extract_calls == []
    env.write.assert_not_called()
    stdout = capsys.readouterr().out
    assert f"project=work: wrote 6 sessions to {out}" in stdout
    assert "FINAL out_dir exists=True files=2" in stdout


def test_main_project_mode_with_no_dbs_reports_zero_files(env, capsys):
    out = _os.path.join(env.raw, "opencode-work")

    assert E.main(cfg_for(env), project="work") == 0
    assert env.filtered_calls == []
    stdout = capsys.readouterr().out
    assert f"project=work: wrote 0 sessions to {out}" in stdout
    assert "FINAL out_dir exists=True files=0" in stdout


def test_cli_extract_dispatch_forwards_label(env, monkeypatch):
    # cli._dispatch parses --label via _parse_label, so the flag reaches E.main.
    # (Project-mode arguments are covered directly on E.main above.)
    fake_main = MagicMock(return_value=9)
    monkeypatch.setattr(E, "main", fake_main)
    cfg = cfg_for(env)
    monkeypatch.setattr(cfg, "ensure_dirs", MagicMock())

    assert cli._dispatch(["cli", "extract", "--label=nas"], cfg=cfg) == 0
    fake_main.assert_called_once_with(cfg, label="nas", project=None)


def test_cli_extract_dispatch_without_flags_passes_none(env, monkeypatch, capsys):
    fake_main = MagicMock(return_value=0)
    monkeypatch.setattr(E, "main", fake_main)
    cfg = cfg_for(env)
    monkeypatch.setattr(cfg, "ensure_dirs", MagicMock())

    assert cli._dispatch(["cli", "extract"], cfg=cfg) == 0
    fake_main.assert_called_once_with(cfg, label=None, project=None)
    assert "[extract] wrote 0 sessions" in capsys.readouterr().out
