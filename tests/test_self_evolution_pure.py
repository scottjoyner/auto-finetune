"""Offline, deterministic coverage for the pure helpers in ``src.self_evolution``.

Only the hermetic surface is exercised:

* ``next_checkpoint`` (integer arithmetic),
* ``build_checkpoint_matrix`` (projection over the static ``CKPT_MAP``),
* ``evaluate_checkpoint`` (basename/step parsing and metric projection),
* ``recommend_next_train`` (checkpoint discovery and recommendation thresholds),
* ``run_fleet_test`` (per-node result shaping).

No staging filesystem is read: discovery is driven through a ``tmp_path``
adapter, the wall clock is frozen with a fake ``datetime``, and ``CKPT_MAP`` is
replaced with in-memory copies where thresholds need pinning. There is no
network, SSH, subprocess, GPU, DB or sleep anywhere in this module.
"""
from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from src import self_evolution as SE

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5)
FIXED_TS = FIXED_NOW.isoformat()


@pytest.fixture
def frozen_clock(monkeypatch):
    """Freeze only the module's wall clock; every timestamp becomes FIXED_TS."""
    monkeypatch.setattr(SE, "datetime", SimpleNamespace(now=lambda: FIXED_NOW))
    return FIXED_TS


@pytest.fixture
def adapter_dir(tmp_path, monkeypatch):
    """Point ADAPTER_BASE at a temp dir so no real staging path is read."""
    monkeypatch.setattr(SE, "ADAPTER_BASE", tmp_path)
    return tmp_path


def _seed_checkpoints(root, steps):
    for step in steps:
        (root / f"checkpoint-{step}").mkdir()


# --- static data contracts the helpers project from --------------------------

def test_ckpt_map_entries_expose_fields_the_helpers_project():
    assert SE.CKPT_MAP, "the historical map must not be empty"
    for step, entry in SE.CKPT_MAP.items():
        assert isinstance(step, int)
        assert {"harness", "date", "metrics"} <= set(entry)
        metrics = entry["metrics"]
        assert {"success", "total", "avg_tok_s", "passed"} <= set(metrics)
        assert 0 <= metrics["success"] <= metrics["total"]


# --- next_checkpoint: pure arithmetic ----------------------------------------

def test_next_checkpoint_defaults():
    assert SE.next_checkpoint() == 290
    assert SE.next_checkpoint(current_step=200) == 250
    assert SE.next_checkpoint(increment=25) == 265


@pytest.mark.parametrize(
    "step, increment, expected",
    [
        (0, 50, 50),
        (100, 0, 100),
        (100, -10, 90),
        (-40, 10, -30),
    ],
)
def test_next_checkpoint_arithmetic(step, increment, expected):
    assert SE.next_checkpoint(step, increment) == expected


# --- build_checkpoint_matrix: projection over CKPT_MAP -----------------------

def test_build_checkpoint_matrix_matches_static_map():
    matrix = SE.build_checkpoint_matrix()
    assert len(matrix) == len(SE.CKPT_MAP)
    assert [row["step"] for row in matrix] == sorted(SE.CKPT_MAP)
    for row, (step, entry) in zip(matrix, sorted(SE.CKPT_MAP.items())):
        assert set(row) == {
            "checkpoint", "model", "step", "harness_version",
            "date", "metrics", "status",
        }
        assert row["checkpoint"] == f"checkpoint-{max(step - 30, 0)}"
        assert row["model"] == "MiniCPM5-2B"
        assert row["step"] == step
        assert row["harness_version"] == entry["harness"]
        assert row["date"] == entry["date"]
        assert row["metrics"] == entry["metrics"]
        assert row["status"] == ("active" if step == 240 else "archived")
    assert json.loads(json.dumps(matrix)) == matrix


def test_build_checkpoint_matrix_leaves_source_map_intact():
    before = json.loads(json.dumps(SE.CKPT_MAP))
    SE.build_checkpoint_matrix()
    assert json.loads(json.dumps(SE.CKPT_MAP)) == before


def test_build_checkpoint_matrix_clamps_step_and_marks_final_active(monkeypatch):
    custom = {
        10: {"harness": "v0", "date": "d10", "metrics": {"success": 1, "total": 1}},
        240: {"harness": "v-final", "date": "d240",
              "metrics": {"success": 4, "total": 4}},
    }
    monkeypatch.setattr(SE, "CKPT_MAP", custom)
    rows = SE.build_checkpoint_matrix()
    assert [r["checkpoint"] for r in rows] == ["checkpoint-0", "checkpoint-210"]
    assert [r["status"] for r in rows] == ["archived", "active"]
    assert rows[0]["metrics"] == custom[10]["metrics"]
    assert rows[1]["harness_version"] == "v-final"


# --- evaluate_checkpoint: path parsing + metric projection -------------------

def test_evaluate_checkpoint_known_step(frozen_clock):
    out = SE.evaluate_checkpoint("/fake/adapters/checkpoint-240", "v5.1")
    assert out == {
        "checkpoint": "/fake/adapters/checkpoint-240",
        "harness_version": "v5.1",
        "step": 240,
        "success_rate": 1.0,
        "avg_tok_s": 76.0,
        "passed_tasks": SE.CKPT_MAP[240]["metrics"]["passed"],
        "eval_timestamp": frozen_clock,
    }


def test_evaluate_checkpoint_parses_basename_only(frozen_clock):
    # The parent directory contains a decoy step; only the basename counts.
    out = SE.evaluate_checkpoint("/fake/checkpoint-999/run/checkpoint-120", "h")
    assert out["step"] == 120
    assert out["success_rate"] == pytest.approx(2 / 5)
    assert out["avg_tok_s"] == 75.3
    assert out["passed_tasks"] == SE.CKPT_MAP[120]["metrics"]["passed"]
    assert out["checkpoint"] == "/fake/checkpoint-999/run/checkpoint-120"


def test_evaluate_checkpoint_unknown_step_defaults(frozen_clock):
    out = SE.evaluate_checkpoint("checkpoint-9999", "h")
    assert out["step"] == 9999
    assert out["success_rate"] == 0.0
    assert out["avg_tok_s"] == 0
    assert out["passed_tasks"] == []
    assert out["eval_timestamp"] == frozen_clock


def test_evaluate_checkpoint_missing_metric_keys_use_defaults(frozen_clock, monkeypatch):
    monkeypatch.setattr(SE, "CKPT_MAP", {
        42: {"harness": "vX", "metrics": {"success": 1}},  # no total/tok/passed
    })
    out = SE.evaluate_checkpoint("checkpoint-42", "vX")
    assert out["success_rate"] == 1.0  # missing total -> divisor 1
    assert out["avg_tok_s"] == 0
    assert out["passed_tasks"] == []
    assert out["eval_timestamp"] == frozen_clock


def test_evaluate_checkpoint_prints_banner(frozen_clock, capsys):
    SE.evaluate_checkpoint("checkpoint-240", "v-final")
    assert capsys.readouterr().out == (
        "=== Evaluating checkpoint: checkpoint-240 (harness: v-final) ===\n"
    )


def test_evaluate_checkpoint_model_name_is_not_projected(frozen_clock):
    first = SE.evaluate_checkpoint("checkpoint-240", "h")
    other = SE.evaluate_checkpoint("checkpoint-240", "h", model_name="another-model")
    assert first == other


# --- recommend_next_train: discovery + thresholds ----------------------------

def test_recommend_full_contract(adapter_dir, frozen_clock):
    _seed_checkpoints(adapter_dir, [240])
    assert SE.recommend_next_train() == {
        "current_checkpoint": "checkpoint-240",
        "current_step": 240,
        "harness_version": "v5.1",
        "success_rate": 1.0,
        "avg_tok_s": 76.0,
        "next_checkpoint": "checkpoint-290",
        "recommended_epochs": 2,
        "recommended_lr": "1e-4",
        "recommended_data_augmentation": "none",
        "timestamp": frozen_clock,
    }


def test_recommend_sorts_checkpoints_numerically(adapter_dir):
    _seed_checkpoints(adapter_dir, [30, 240, 120])  # lexicographic last is "30"
    (adapter_dir / "README").write_text("not a checkpoint")
    rec = SE.recommend_next_train()
    assert rec["current_checkpoint"] == "checkpoint-240"
    assert rec["current_step"] == 240


def test_recommend_empty_adapter_dir_falls_back_to_final(adapter_dir):
    rec = SE.recommend_next_train()
    assert rec["current_checkpoint"] == "checkpoint-240"
    assert rec["current_step"] == 240
    assert rec["success_rate"] == 1.0
    assert rec["avg_tok_s"] == 76.0


def test_recommend_low_success_rate_changes_lr_and_augmentation(adapter_dir):
    _seed_checkpoints(adapter_dir, [120])
    rec = SE.recommend_next_train()
    assert rec["current_checkpoint"] == "checkpoint-120"
    assert rec["harness_version"] == "v4"
    assert rec["success_rate"] == 0.4
    assert rec["avg_tok_s"] == 75.3
    assert rec["next_checkpoint"] == "checkpoint-170"
    assert rec["recommended_epochs"] == 2
    assert rec["recommended_lr"] == "2e-4"
    assert rec["recommended_data_augmentation"] == "more function-creation examples"


@pytest.mark.parametrize(
    "success, total, rate, lr, augmentation",
    [
        (0, 1, 0.0, "2e-4", "more function-creation examples"),
        (9, 10, 0.9, "2e-4", "more function-creation examples"),   # strict > 0.9
        (19, 20, 0.95, "1e-4", "more function-creation examples"),  # < 1.0 augments
        (20, 20, 1.0, "1e-4", "none"),
    ],
)
def test_recommend_threshold_boundaries(
    adapter_dir, monkeypatch, success, total, rate, lr, augmentation
):
    _seed_checkpoints(adapter_dir, [77])
    monkeypatch.setattr(SE, "CKPT_MAP", {
        77: {"harness": "vX", "date": "d77",
             "metrics": {"success": success, "total": total, "avg_tok_s": 50.0}},
    })
    rec = SE.recommend_next_train()
    assert rec["success_rate"] == rate
    assert rec["recommended_lr"] == lr
    assert rec["recommended_data_augmentation"] == augmentation
    assert rec["harness_version"] == "vX"
    assert rec["avg_tok_s"] == 50.0
    assert rec["next_checkpoint"] == "checkpoint-127"


def test_recommend_unknown_step_defaults(adapter_dir):
    _seed_checkpoints(adapter_dir, [999])
    rec = SE.recommend_next_train()
    assert rec["harness_version"] == "unknown"
    assert rec["success_rate"] == 0.0
    assert rec["avg_tok_s"] == 0
    assert rec["next_checkpoint"] == "checkpoint-1049"
    assert rec["recommended_lr"] == "2e-4"
    assert rec["recommended_data_augmentation"] == "more function-creation examples"


# --- run_fleet_test: per-node result shaping ---------------------------------

def test_run_fleet_test_default_local_node(frozen_clock):
    out = SE.run_fleet_test("v6", "minicpm5-2b")
    assert list(out) == ["xwing"]
    assert out["xwing"] == {
        "node": "xwing",
        "harness_version": "v6",
        "model": "minicpm5-2b",
        "timestamp": frozen_clock,
        "results": {
            "latency_ms": 47.2,
            "throughput_tok_s": 76.0,
            "tasks_pass": 3 / 4,
        },
    }


def test_run_fleet_test_node_classes(frozen_clock):
    nodes = ["xwing", "100.0.0.1", "r9700", "10.0.0.2"]
    out = SE.run_fleet_test("v7", "m", nodes)
    assert list(out) == nodes
    assert out["100.0.0.1"]["results"] == {
        "status": "unavailable", "notes": "SSH unreachable",
    }
    assert out["r9700"]["results"] == {"status": "pending"}
    assert out["10.0.0.2"]["results"] == {"status": "pending"}
    for node, result in out.items():
        assert result["node"] == node
        assert result["harness_version"] == "v7"
        assert result["model"] == "m"
        assert result["timestamp"] == frozen_clock


def test_run_fleet_test_empty_nodes():
    assert SE.run_fleet_test("v6", "m", []) == {}
