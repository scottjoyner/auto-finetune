"""Offline tests for src.pipeline_health.check_pipeline / validate_synergy."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.pipeline_health import check_pipeline, validate_synergy


class FakeConfig:
    """Minimal Config stand-in: pipeline_health only needs path(name)."""

    def __init__(self, root):
        self.paths = {
            "raw_dir": str(root / "raw"),
            "cleaned_dir": str(root / "cleaned"),
            "dataset_dir": str(root / "datasets"),
        }

    def path(self, name):
        return self.paths[name]


@pytest.fixture
def cfg(tmp_path):
    """Fake config pointing at three empty stage dirs under tmp_path."""
    for directory in ("raw", "cleaned", "datasets"):
        (tmp_path / directory).mkdir()
    return FakeConfig(tmp_path)


def _valid_pipeline(cfg):
    """Populate all three stages with valid data."""
    raw_dir, cleaned_dir, dataset_dir = (cfg.path(n) for n in
                                         ("raw_dir", "cleaned_dir", "dataset_dir"))
    (Path(raw_dir) / "hermes").mkdir()
    (Path(cleaned_dir) / "hermes").mkdir()
    (Path(raw_dir) / "hermes" / "a.json").write_text(json.dumps({"id": "a"}))
    (Path(cleaned_dir) / "hermes" / "a.json").write_text(
        json.dumps({"messages": [{"role": "user"}]})
    )
    (Path(dataset_dir) / "train.jsonl").write_text(
        json.dumps({"messages": []}) + "\n" + json.dumps({"messages": []}) + "\n"
    )


# --- check_pipeline -------------------------------------------------------


def test_check_pipeline_healthy(cfg):
    _valid_pipeline(cfg)
    result = check_pipeline(cfg)
    assert result["status"] == "healthy"
    assert result["errors"] == []
    assert {name: stage["status"] for name, stage in result["stages"].items()} == {
        "raw": "ok", "cleaned": "ok", "dataset": "ok"
    }
    assert result["stages"]["dataset"]["total_rows"] == 2
    assert "raw=1 files, cleaned=1 files, dataset=1 files" in result["summary"]


def test_check_pipeline_all_dirs_missing_is_broken(tmp_path):
    result = check_pipeline(FakeConfig(tmp_path))
    assert result["status"] == "broken"
    assert len(result["errors"]) == 3
    assert all(stage["status"] == "missing" for stage in result["stages"].values())


def test_check_pipeline_one_missing_dir_is_degraded(tmp_path):
    (tmp_path / "raw").mkdir()
    result = check_pipeline(FakeConfig(tmp_path))
    assert result["status"] == "degraded"
    assert len(result["errors"]) == 2
    assert result["stages"]["raw"]["status"] == "ok"


def test_check_pipeline_corrupt_raw_json_degrades(cfg):
    (Path(cfg.path("raw_dir")) / "bad.json").write_text("{not json")
    result = check_pipeline(cfg)
    assert result["status"] == "degraded"
    assert result["stages"]["raw"]["files"] == 1
    assert any("corrupt JSON files in raw_dir" in e for e in result["errors"])


def test_check_pipeline_invalid_cleaned_record_degrades(cfg):
    (Path(cfg.path("cleaned_dir")) / "bad.json").write_text(json.dumps({"foo": "bar"}))
    result = check_pipeline(cfg)
    assert result["status"] == "degraded"
    assert any("invalid cleaned files" in e for e in result["errors"])


def test_check_pipeline_bad_jsonl_line_degrades(cfg):
    (Path(cfg.path("dataset_dir")) / "bad.jsonl").write_text("{oops}\n")
    result = check_pipeline(cfg)
    assert result["status"] == "degraded"
    assert result["stages"]["dataset"]["errors"]
    assert any("bad.jsonl" in e for e in result["errors"])


# --- validate_synergy -----------------------------------------------------


def test_validate_synergy_matching_dirs_and_dataset(cfg):
    _valid_pipeline(cfg)
    assert validate_synergy(cfg) == []


def test_validate_synergy_flat_json_sources(cfg):
    (Path(cfg.path("raw_dir")) / "a.json").write_text("{}")
    (Path(cfg.path("cleaned_dir")) / "a.json").write_text("{}")
    (Path(cfg.path("dataset_dir")) / "out.jsonl").write_text("")
    assert validate_synergy(cfg) == []


def test_validate_synergy_flags_orphaned_cleaned_entry(cfg):
    (Path(cfg.path("raw_dir")) / "hermes").mkdir()
    (Path(cfg.path("cleaned_dir")) / "hermes").mkdir()
    (Path(cfg.path("cleaned_dir")) / "stray").mkdir()
    (Path(cfg.path("dataset_dir")) / "out.jsonl").write_text("")
    issues = validate_synergy(cfg)
    assert len(issues) == 1
    assert "not found in raw_dir" in issues[0]
    assert "stray" in issues[0]


def test_validate_synergy_allows_derived_reasoning_dir(cfg):
    (Path(cfg.path("raw_dir")) / "hermes").mkdir()
    (Path(cfg.path("cleaned_dir")) / "hermes").mkdir()
    (Path(cfg.path("cleaned_dir")) / "hermes-reasoning").mkdir()
    (Path(cfg.path("dataset_dir")) / "out.jsonl").write_text("")
    assert validate_synergy(cfg) == []


def test_validate_synergy_flags_missing_dataset(cfg):
    (Path(cfg.path("raw_dir")) / "hermes").mkdir()
    (Path(cfg.path("cleaned_dir")) / "hermes").mkdir()
    issues = validate_synergy(cfg)
    assert issues == ["cleaned data exists but no .jsonl dataset files found"]


def test_validate_synergy_ignores_missing_dirs(tmp_path):
    # Both checks are guarded by directory existence; absent dirs are not issues.
    assert validate_synergy(FakeConfig(tmp_path)) == []
