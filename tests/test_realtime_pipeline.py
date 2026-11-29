"""Hermetic tests for src.realtime_pipeline (imports + pure/side-effect-free logic).

No subprocess, trainer, network, DB or GPU is touched. All paths point into
tmp_path, and the CLI entry point is exercised with a stub pipeline.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

from src import realtime_pipeline as RP
from src.config import Config


def _cfg(tmp_path):
    """Config whose state/data paths are all inside tmp_path."""
    return Config(raw={"paths": {
        "analysis_dir": str(tmp_path / "analysis"),
        "raw_dir": str(tmp_path / "data" / "raw"),
        "cleaned_dir": str(tmp_path / "data" / "cleaned"),
        "dataset_dir": str(tmp_path / "data" / "datasets"),
    }})


def test_module_imports_and_public_api():
    """The module imports without external services and exposes its API."""
    assert RP.__name__ == "src.realtime_pipeline"
    assert callable(RP.RealtimePipeline)
    assert callable(RP.main)
    state = RP.PipelineState()
    assert isinstance(state, RP.PipelineState)


def test_pipeline_state_defaults_and_dict_round_trip():
    state = RP.PipelineState()
    assert state.current_phase == "idle"
    assert state.last_error is None
    assert state.min_new_for_train == 50
    assert state.min_interval_train == 3600
    assert RP.PipelineState(**asdict(state)) == state


def test_load_state_missing_or_corrupt_returns_defaults(tmp_path):
    cfg = _cfg(tmp_path)
    missing = RP.RealtimePipeline(cfg)
    assert missing.state == RP.PipelineState()
    assert missing.state_path.endswith("realtime-pipeline-state.json")

    state_file = tmp_path / "analysis" / "realtime-pipeline-state.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text("not json")
    assert RP.RealtimePipeline(cfg).state == RP.PipelineState()


def test_load_state_filters_unknown_keys(tmp_path):
    state_file = tmp_path / "analysis" / "realtime-pipeline-state.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text(json.dumps({
        "total_trained": 12,
        "current_phase": "idle",
        "not_a_real_field": "ignored",
    }))
    pipeline = RP.RealtimePipeline(_cfg(tmp_path))
    assert pipeline.state.total_trained == 12
    assert not hasattr(pipeline.state, "not_a_real_field")


def test_save_state_round_trip(tmp_path):
    pipeline = RP.RealtimePipeline(_cfg(tmp_path))
    pipeline.state.total_extracted = 7
    pipeline.state.new_since_train = 3
    pipeline.state.current_phase = "formatting"
    pipeline._save_state()

    saved = json.loads((tmp_path / "analysis" / "realtime-pipeline-state.json").read_text())
    assert saved["total_extracted"] == 7
    assert RP.RealtimePipeline(_cfg(tmp_path)).state == pipeline.state


def test_count_helpers_use_only_configured_paths(tmp_path):
    pipeline = RP.RealtimePipeline(_cfg(tmp_path))
    raw = tmp_path / "data" / "raw" / "nested"
    raw.mkdir(parents=True)
    (raw / "a.json").write_text("{}")
    (raw / "b.json").write_text("{}")
    (raw / "skip.txt").write_text("nope")
    assert pipeline._count_raw_files() == 2

    cleaned = tmp_path / "data" / "cleaned"
    cleaned.mkdir(parents=True)
    (cleaned / "c.json").write_text("{}")
    assert pipeline._count_cleaned_files() == 1

    dataset = tmp_path / "data" / "datasets"
    dataset.mkdir(parents=True)
    (dataset / "train.jsonl").write_text('{"a": 1}\n\n{"b": 2}\n')
    assert pipeline._count_dataset_rows() == 2


def _isolated_pipeline(tmp_path, **state_fields):
    pipeline = RP.RealtimePipeline(_cfg(tmp_path))
    for key, value in state_fields.items():
        setattr(pipeline.state, key, value)
    return pipeline


def test_should_train_blocks_on_threshold_or_cooldown(tmp_path, monkeypatch):
    monkeypatch.setattr(RP, "assess_freshness", lambda cfg: SimpleNamespace(
        overall_staleness="fresh", recommendations=[]))

    pipeline = _isolated_pipeline(tmp_path, new_since_train=49, last_train=0.0,
                                  min_new_for_train=50)
    monkeypatch.setattr(RP, "time", SimpleNamespace(time=lambda: 10_000.0))
    assert pipeline._should_train() is False

    pipeline.state.new_since_train = 50
    pipeline.state.last_train = 9_999.0  # cooldown still active
    assert pipeline._should_train() is False

    pipeline.state.last_train = 6_000.0  # cooldown expired
    assert pipeline._should_train() is True


def test_should_train_blocks_when_data_is_critical(tmp_path, monkeypatch):
    fired = []
    monkeypatch.setattr(RP, "assess_freshness", lambda cfg: SimpleNamespace(
        overall_staleness="critical", recommendations=["stale"]))
    monkeypatch.setattr(RP.AlertManager, "fire",
                        lambda self, *args: fired.append(args))
    pipeline = _isolated_pipeline(tmp_path, new_since_train=100, last_train=0.0)
    monkeypatch.setattr(RP, "time", SimpleNamespace(time=lambda: 10_000.0))
    assert pipeline._should_train() is False
    assert fired and fired[0][0] == "critical"


def test_main_parses_args_without_running_a_real_pipeline(monkeypatch):
    calls = []

    instances = []

    class StubPipeline:
        def __init__(self, cfg):
            self.cfg = cfg
            self.state = RP.PipelineState()
            instances.append(self)
            calls.append(("init", cfg))

        def run_once(self):
            calls.append(("once",))
            return {"extraction": False}

        def run_loop(self, interval):
            calls.append(("loop", interval))

    monkeypatch.setattr(RP, "load", lambda: "cfg")
    monkeypatch.setattr(RP, "RealtimePipeline", StubPipeline)
    assert RP.main(["--mode=once", "--min-new=7"]) == 0
    assert calls[0][1] == "cfg"
    assert calls[1] == ("once",)
    assert instances[0].state.min_new_for_train == 7

    calls.clear()
    assert RP.main(["--mode=loop", "--interval=15"]) == 0
    assert ("loop", 15) in calls
    assert instances[1].state.min_new_for_train == 50  # default
