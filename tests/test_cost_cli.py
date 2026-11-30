"""Hermetic CLI tests for ``src.cost.main``.

All state is confined to ``tmp_path`` (the analysis dir and the checkpoint
output dir are redirected there) and wall-clock time is pinned, so these tests
never touch the real analysis tree, a GPU, or the network. Each CLI invocation
builds a fresh :class:`CostTracker`, which also exercises the JSON reload path.
"""
from __future__ import annotations

import json
import time
import types

import pytest
from conftest import make_cfg

from src import cost as cost_mod
from src.cost import COSTS_FILE, main

PROG = "cli"


@pytest.fixture
def cost_env(tmp_path):
    """Config whose analysis + checkpoint dirs live under tmp_path."""
    analysis = tmp_path / "analysis"
    checkpoints = tmp_path / "checkpoints"
    cfg = make_cfg(
        paths={"analysis_dir": str(analysis)},
        train={"output_dir": str(checkpoints)},
    )
    return cfg, analysis / "costs" / COSTS_FILE, checkpoints


@pytest.fixture
def frozen_clock(monkeypatch):
    """Replace the clock seen by src.cost with a deterministic stand-in."""
    state = {"now": 1_700_000_000.0}

    def localtime(ts=None):
        # gmtime keeps the formatted history timestamps independent of TZ.
        return time.gmtime(state["now"] if ts is None else ts)

    fake = types.SimpleNamespace(
        time=lambda: state["now"],
        localtime=localtime,
        strftime=time.strftime,
    )
    monkeypatch.setattr(cost_mod, "time", fake)
    return state


def _read(costs_file):
    return json.loads(costs_file.read_text())


def _record(label, **flags):
    args = [PROG, "cost-record", f"--label={label}"]
    for key, value in flags.items():
        args.append(f"--{key.replace('_', '-')}={value}")
    return args


# --- default / unknown command ---------------------------------------------

def test_no_command_defaults_to_summary(cost_env, capsys):
    cfg, costs_file, _ = cost_env
    assert main(cfg, [PROG]) == 0
    out = capsys.readouterr().out
    assert "[cost-summary]" in out
    assert "runs: 0" in out
    assert not costs_file.exists()


def test_unknown_command_prints_help(cost_env, capsys):
    cfg, costs_file, _ = cost_env
    assert main(cfg, [PROG, "bogus"]) == 0
    out = capsys.readouterr().out
    assert "Commands:" in out
    assert "cost-record" in out
    assert not costs_file.exists()


# --- cost-record validation -------------------------------------------------

def test_cost_record_requires_label(cost_env, capsys):
    cfg, costs_file, _ = cost_env
    assert main(cfg, [PROG, "cost-record"]) == 2
    assert "[error] cost-record requires --label=<name>" in capsys.readouterr().out
    assert not costs_file.exists()


@pytest.mark.parametrize("flag, value, message", [
    ("hours", "abc", "hours must be a number"),
    ("hours", "-1", "hours must be >= 0"),
    ("eval-hours", "abc", "eval-hours must be a number"),
    ("eval-hours", "-2.5", "eval-hours must be >= 0"),
])
def test_cost_record_rejects_bad_numbers(cost_env, capsys, flag, value, message):
    cfg, costs_file, _ = cost_env
    assert main(cfg, [PROG, "cost-record", "--label=x", f"--{flag}={value}"]) == 2
    out = capsys.readouterr().out
    assert "[error]" in out and message in out
    assert not costs_file.exists()


# --- cost-record success ----------------------------------------------------

def test_cost_record_persists_entry_and_computes_total(cost_env, frozen_clock, capsys):
    cfg, costs_file, _ = cost_env
    assert main(cfg, [PROG, "cost-record", "--label=combined", "--hours=8.5",
                      "--eval-hours=1.5", "--gpu=Radeon", "--notes=first run"]) == 0
    out = capsys.readouterr().out
    assert "[cost-record] recorded run-1700000000" in out
    assert "label: combined" in out
    assert "training: 8.5h" in out
    assert "eval: 1.5h" in out
    assert "total: 10.0h" in out

    entries = _read(costs_file)
    assert len(entries) == 1
    assert entries[0] == {
        "entry_id": "run-1700000000",
        "label": "combined",
        "timestamp": 1_700_000_000.0,
        "training_hours": 8.5,
        "eval_hours": 1.5,
        "total_hours": 10.0,
        "gpu_name": "Radeon",
        "gpu_hours": None,
        "disk_usage_mb": None,
        "checkpoints_mb": None,
        "cost_usd": None,
        "notes": "first run",
        "run_id": None,
    }


def test_cost_record_defaults_when_flags_are_absent(cost_env, frozen_clock, capsys):
    cfg, costs_file, _ = cost_env
    assert main(cfg, [PROG, "cost-record", "--label=ssd"]) == 0
    out = capsys.readouterr().out
    assert "training: 0.0h" in out
    assert "total: 0.0h" in out
    assert "eval:" not in out
    assert "checkpoints:" not in out

    entry = _read(costs_file)[0]
    assert (entry["training_hours"], entry["eval_hours"], entry["total_hours"]) == (
        0.0, None, 0.0)


def test_cost_record_detects_checkpoint_disk_usage(cost_env, frozen_clock, capsys):
    cfg, costs_file, checkpoints = cost_env
    weights = checkpoints / "toolcall-v5-3b-combined" / "weights.bin"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x" * (1024 * 1024))  # exactly 1 MB

    assert main(cfg, [PROG, "cost-record", "--label=combined", "--hours=1"]) == 0
    assert "checkpoints: 1MB" in capsys.readouterr().out
    assert _read(costs_file)[0]["checkpoints_mb"] == 1.0


# --- cost-summary -----------------------------------------------------------

def test_cost_summary_empty(cost_env, capsys):
    cfg, _, _ = cost_env
    assert main(cfg, [PROG, "cost-summary"]) == 0
    out = capsys.readouterr().out
    assert "[cost-summary]" in out
    assert "runs: 0" in out
    assert "total hours: 0.0" in out
    assert "by label:" not in out


def test_cost_summary_aggregates_filters_and_sorts_by_hours(cost_env, frozen_clock, capsys):
    cfg, _, _ = cost_env
    frozen_clock["now"] = 1000.0
    assert main(cfg, _record("ssd", hours=2)) == 0
    frozen_clock["now"] = 2000.0
    assert main(cfg, _record("combined", hours=8, eval_hours=2)) == 0
    capsys.readouterr()

    assert main(cfg, [PROG, "cost-summary"]) == 0
    out = capsys.readouterr().out
    assert "runs: 2" in out
    assert "total hours: 12.0" in out
    assert "training hours: 10.0" in out
    assert "eval hours: 2.0" in out
    assert "avg hours/run: 6.0" in out
    assert "combined: 1 runs, 10.0h" in out
    assert "ssd: 1 runs, 2.0h" in out
    assert out.index("combined:") < out.index("ssd:")  # sorted by total hours desc

    assert main(cfg, [PROG, "cost-summary", "--label=ssd"]) == 0
    filtered = capsys.readouterr().out
    assert "runs: 1" in filtered
    assert "total hours: 2.0" in filtered
    assert "ssd: 1 runs" in filtered


# --- cost-history -----------------------------------------------------------

def test_cost_history_empty(cost_env, capsys):
    cfg, _, _ = cost_env
    assert main(cfg, [PROG, "cost-history"]) == 0
    assert "[cost-history] no entries" in capsys.readouterr().out


@pytest.mark.parametrize("value, message", [
    ("abc", "limit must be an integer"),
    ("0", "limit must be >= 1"),
])
def test_cost_history_rejects_bad_limit(cost_env, capsys, value, message):
    cfg, _, _ = cost_env
    assert main(cfg, [PROG, "cost-history", f"--limit={value}"]) == 2
    out = capsys.readouterr().out
    assert "[error]" in out and message in out


def test_cost_history_lists_entries_with_notes_and_filter(cost_env, frozen_clock, capsys):
    cfg, _, _ = cost_env
    assert main(cfg, [PROG, "cost-record", "--label=ssd", "--hours=2",
                      "--notes=short run"]) == 0
    assert main(cfg, [PROG, "cost-record", "--label=combined", "--hours=4"]) == 0
    capsys.readouterr()

    assert main(cfg, [PROG, "cost-history"]) == 0
    out = capsys.readouterr().out
    assert "[cost-history] 2 entries:" in out
    assert "[ssd] 2023-11-14 22:13 2.0h" in out
    assert "[combined] 2023-11-14 22:13 4.0h" in out
    assert "short run" in out

    assert main(cfg, [PROG, "cost-history", "--label=ssd"]) == 0
    filtered = capsys.readouterr().out
    assert "[cost-history] 1 entries:" in filtered
    assert "[ssd]" in filtered
    assert "[combined]" not in filtered


def test_cost_history_limit_caps_listed_entries(cost_env, frozen_clock, capsys):
    cfg, _, _ = cost_env
    for label in ("a", "b", "c"):
        frozen_clock["now"] += 3600.0
        assert main(cfg, _record(label, hours=1)) == 0
    capsys.readouterr()

    assert main(cfg, [PROG, "cost-history", "--limit=2"]) == 0
    out = capsys.readouterr().out
    assert "[cost-history] 2 entries:" in out
    assert sum(line.startswith("  [") for line in out.splitlines()) == 2
