"""Tests for src.pipeline_health.main() --json output with a mocked config."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from src import pipeline_health as PH
from src.config import Config


@pytest.fixture
def mock_config(tmp_path, monkeypatch):
    """Patch src.config.load with a Config pointing at isolated tmp dirs."""
    cfg = Config(raw={"paths": {
        "raw_dir": str(tmp_path / "raw"),
        "cleaned_dir": str(tmp_path / "cleaned"),
        "dataset_dir": str(tmp_path / "datasets"),
    }})
    for d in cfg.paths.values():
        os.makedirs(d, exist_ok=True)
    load_mock = Mock(return_value=cfg)
    # main() does `from src.config import load` at call time, so patching the
    # module attribute replaces the config the CLI sees without touching disk.
    monkeypatch.setattr("src.config.load", load_mock)
    return cfg, load_mock


def _stages_dirs(cfg):
    return tuple(Path(cfg.path(k)) for k in ("raw_dir", "cleaned_dir", "dataset_dir"))


def test_main_json_healthy(mock_config, capsys):
    cfg, load_mock = mock_config
    raw, cleaned, dataset = _stages_dirs(cfg)
    (raw / "session.json").write_text(json.dumps({"messages": []}))
    (cleaned / "session.json").write_text(json.dumps({"messages": [{"role": "user"}]}))
    (dataset / "train.jsonl").write_text('{"messages": []}\n{"messages": []}\n')

    rc = PH.main(["--json"])

    load_mock.assert_called_once_with()
    out = capsys.readouterr().out
    # Strict parse: --json must emit only the JSON document, no banner lines.
    payload = json.loads(out)
    assert rc == 0
    assert set(payload) == {"health", "synergy_issues"}
    assert payload["synergy_issues"] == []

    health = payload["health"]
    assert health["status"] == "healthy"
    assert health["errors"] == []
    assert health["summary"] == "Pipeline healthy: raw=1 files, cleaned=1 files, dataset=1 files"
    assert set(health["stages"]) == {"raw", "cleaned", "dataset"}
    assert health["stages"]["raw"] == {
        "status": "ok", "path": str(raw), "files": 1, "errors": [],
    }
    assert health["stages"]["cleaned"]["status"] == "ok"
    assert health["stages"]["cleaned"]["path"] == str(cleaned)
    assert health["stages"]["dataset"]["files"] == 1
    assert health["stages"]["dataset"]["total_rows"] == 2


def test_main_json_degraded_reports_errors(mock_config, capsys):
    cfg, _ = mock_config
    raw, cleaned, dataset = _stages_dirs(cfg)
    (raw / "broken.json").write_text("{not json")
    # cleaned and dataset dirs exist but hold no data files.

    rc = PH.main(["--json"])

    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["health"]["status"] == "degraded"
    assert payload["health"]["stages"]["raw"]["status"] == "degraded"
    assert any("raw: degraded" in e and "corrupt JSON" in e
               for e in payload["health"]["errors"])
    assert payload["synergy_issues"] == []


def test_main_json_broken_when_all_dirs_missing(mock_config, capsys):
    cfg, _ = mock_config
    for d in _stages_dirs(cfg):
        shutil.rmtree(d)

    rc = PH.main(["--json"])

    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    health = payload["health"]
    assert health["status"] == "broken"
    assert len(health["errors"]) == 3
    for name in ("raw", "cleaned", "dataset"):
        stage = health["stages"][name]
        assert stage["status"] == "missing"
        assert stage["files"] == 0
        assert any(f"{name}_dir does not exist" in e for e in stage["errors"])
    assert health["summary"] == "Pipeline broken: raw=0 files, cleaned=0 files, dataset=0 files"


def test_main_json_exposes_synergy_issues(mock_config, capsys):
    cfg, _ = mock_config
    raw, cleaned, _ = _stages_dirs(cfg)
    # A cleaned subdir with no matching raw source, and no .jsonl dataset.
    orphan = cleaned / "orphan"
    orphan.mkdir()
    (orphan / "one.json").write_text(json.dumps({"messages": []}))

    rc = PH.main(["--json"])

    payload = json.loads(capsys.readouterr().out)
    # Health is good, so the exit code is 0; synergy issues are reported in JSON.
    assert rc == 0
    assert payload["health"]["status"] == "healthy"
    issues = payload["synergy_issues"]
    assert any("entries not found in raw_dir" in i for i in issues)
    assert any("no .jsonl dataset files" in i for i in issues)


def test_main_without_json_flag_prints_text(mock_config, capsys):
    cfg, _ = mock_config
    raw, _, _ = _stages_dirs(cfg)
    (raw / "session.json").write_text(json.dumps({"messages": []}))

    rc = PH.main([])

    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("[pipeline-health] ")
    assert "synergy: OK" in out
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)
