"""Hermetic coverage for the two read-only CLI status commands in cli.main.

``coordination-status`` is handled directly in ``main()`` (before any lease is
taken); ``harvest-status`` falls through to ``_dispatch()`` and is delegated to
``src.harvest.main``. Neither command was exercised by the existing dispatch
tests. Everything here uses tmp_path paths (TMPDIR is expected to live under
/media/scott/data/scratch) and stubs the /proc scan, so no GPU, network, real
config, or host training process is involved.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import src.cli as cli
import src.harvest as harvest
import src.locking as locking
from src.config import Config


def _cfg(tmp_path: Path, *, db_path: str = "") -> Config:
    """A fully temp-rooted Config with no enabled sources by default."""
    return Config({
        "sources": {
            "opencode": {"db_path": db_path, "extra_dbs": []},
            "hermes": {"dir": "", "enabled": False},
        },
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "cleaned_dir": str(tmp_path / "cleaned"),
            "dataset_dir": str(tmp_path / "datasets"),
            "analysis_dir": str(tmp_path / "analysis"),
            "lock_dir": str(tmp_path / "locks"),
        },
    })


@pytest.fixture
def loaded_cfg(tmp_path, monkeypatch):
    """cli.main() loads config itself; point it at a temp-rooted Config."""
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(cli, "load", lambda *a, **k: cfg)
    return cfg


# ---------------------------------------------------------------------------
# harvest-status (dispatched by _dispatch -> src.harvest.main)
# ---------------------------------------------------------------------------

def test_harvest_status_dispatches_with_loaded_config(loaded_cfg, monkeypatch):
    """main() routes harvest-status to harvest.main with the config it loaded."""
    seen = {}

    def fake_main(cfg):
        seen["cfg"] = cfg
        return 7

    monkeypatch.setattr(harvest, "main", fake_main)
    assert cli.main(["cli", "harvest-status"]) == 7
    assert seen["cfg"] is loaded_cfg


def test_harvest_status_reports_no_source_plan(loaded_cfg, capsys):
    """No configured sources => a clean, empty plan and a zero exit code."""
    assert cli.main(["cli", "harvest-status"]) == 0
    out = capsys.readouterr().out
    assert "[harvest-status]" in out
    assert "should_harvest=False" in out
    assert "should_train=False" in out
    assert "no new data reached the count/time trigger" in out


def test_harvest_status_fails_closed_on_missing_source(tmp_path, monkeypatch, capsys):
    """A configured-but-missing DB surfaces as ERROR and a non-zero exit code."""
    cfg = _cfg(tmp_path, db_path=str(tmp_path / "missing.db"))
    monkeypatch.setattr(cli, "load", lambda *a, **k: cfg)

    assert cli.main(["cli", "harvest-status"]) == 1
    out = capsys.readouterr().out
    assert "[harvest-status]" in out
    assert "ERROR=" in out
    assert "fail closed" in out


# ---------------------------------------------------------------------------
# coordination-status (handled inline by main, before any lease is acquired)
# ---------------------------------------------------------------------------

def test_coordination_status_reports_owners_and_unmanaged_trainers(
        loaded_cfg, monkeypatch, capsys):
    """Owner records come from the temp lock dir; leased trainers are filtered."""
    owner_dir = Path(loaded_cfg.path("lock_dir")) / "owners" / "gpu"
    owner_dir.mkdir(parents=True)
    owner_file = owner_dir / "lease-1.json"
    owner_file.write_text(json.dumps({
        "lease_id": "lease-1", "resource": "gpu", "pid": 111,
        "command": "src.cli train",
    }))

    # Avoid scanning the host /proc: supply a synthetic trainer list instead.
    monkeypatch.setattr(locking, "legacy_training_processes", lambda: [
        {"pid": 111, "command": "src.cli train"},          # holds the lease
        {"pid": 222, "command": "src.cli train --label=x"},  # unmanaged
    ])

    assert cli.main(["cli", "coordination-status"]) == 0
    out = capsys.readouterr().out
    assert f"[coordination-status] lock_dir={loaded_cfg.path('lock_dir')}" in out

    payload = json.loads(out[out.index("{"):])
    assert [r["lease_id"] for r in payload["owners"]] == ["lease-1"]
    assert payload["owners"][0]["owner_file"] == str(owner_file)
    assert [t["pid"] for t in payload["unmanaged_trainers"]] == [222]


def test_coordination_status_does_not_acquire_leases(loaded_cfg, monkeypatch, capsys):
    """The status read must succeed without touching the lease machinery."""
    def forbid(*args, **kwargs):
        raise AssertionError("coordination-status must not acquire leases")

    monkeypatch.setattr(locking, "command_leases", forbid)
    monkeypatch.setattr(locking, "legacy_training_processes", lambda: [])

    assert cli.main(["cli", "coordination-status"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{"):])
    assert payload == {"owners": [], "unmanaged_trainers": []}
