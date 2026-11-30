"""Hermetic tests for the auto-balance CLI entry point.

``src.auto_balance.main`` is the handler behind ``python -m src.cli
auto-balance``. Every test here is rooted in pytest's ``tmp_path`` and injects
a Config directly, so no repo data, shared staging directory, GPU, network, or
on-disk config.yaml is involved. The dispatcher is exercised both with the real
handler (flag propagation end-to-end) and with a stub (return-value propagation).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import pytest

import src.cli as cli
from src.auto_balance import BUCKET_WEIGHTS, main
from src.config import Config

# 3 kept file-edit, 3 kept debug, 1 kept reasoning, and 1 dropped session.
# Weight totals 2.0 + 1.0 + 0.5, so cap=7 samples 3 file-edit (all available),
# 2 debug, and 1 reasoning -- deterministic for a fixed seed.
BUCKET_MAP = {
    "edit-1": {"bucket": "file-edit", "source": "opencode", "difficulty": "easy", "keep": True},
    "edit-2": {"bucket": "file-edit", "source": "opencode", "difficulty": "easy", "keep": True},
    "edit-3": {"bucket": "file-edit", "source": "hermes", "difficulty": "hard", "keep": True},
    "debug-1": {"bucket": "debug", "source": "opencode", "difficulty": "medium", "keep": True},
    "debug-2": {"bucket": "debug", "source": "hermes", "difficulty": "hard", "keep": True},
    "debug-3": {"bucket": "debug", "source": "opencode", "difficulty": "easy", "keep": True},
    "reason-1": {"bucket": "reasoning", "source": "hermes", "difficulty": "hard", "keep": True},
    "drop-1": {"bucket": "file-edit", "source": "hermes", "difficulty": "hard", "keep": False},
}


@dataclass(frozen=True)
class Workspace:
    cfg: Config
    analysis: Path
    cleaned: Path


@pytest.fixture(autouse=True)
def restore_random_state():
    """main() reseeds the global RNG; keep that from leaking to other tests."""
    state = random.getstate()
    yield
    random.setstate(state)


@pytest.fixture
def workspace(tmp_path) -> Workspace:
    analysis = tmp_path / "analysis"
    cleaned = tmp_path / "cleaned" / "nested"
    analysis.mkdir()
    cleaned.mkdir(parents=True)

    (analysis / "buckets.json").write_text(json.dumps(BUCKET_MAP))
    for sid in BUCKET_MAP:
        (cleaned / f"{sid}.json").write_text(
            json.dumps({"session_id": sid, "text": f"record for {sid}"}))
    # load_sessions() must tolerate unrelated / malformed files in cleaned_dir.
    (cleaned / "broken.json").write_text("{not json")

    cfg = Config(raw={"paths": {
        "analysis_dir": str(analysis),
        "cleaned_dir": str(cleaned.parent),
    }})
    return Workspace(cfg=cfg, analysis=analysis, cleaned=cleaned)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_cli_dispatch_forwards_cap_and_out_dir(workspace):
    """The real CLI path parses --cap/--out and reaches main's output files."""
    out = workspace.analysis.parent / "custom-out"

    rc = cli._dispatch(["cli", "auto-balance", "--cap=7",
                        f"--out={out}"], cfg=workspace.cfg)

    assert rc == 0
    records = read_jsonl(out / "train.balanced.jsonl")
    meta = json.loads((out / "balance-meta.json").read_text())
    assert meta["cap"] == 7
    assert meta["seed"] == 42  # no --seed CLI flag; main keeps its default
    assert len(records) == 6
    assert {r["session_id"] for r in records} <= set(BUCKET_MAP)


@pytest.mark.parametrize("command", ["auto-balance", "auto-balance-status"])
def test_cli_dispatch_propagates_handler_result(workspace, monkeypatch, command):
    """Both CLI spellings route to main and return its status verbatim."""
    seen = {}

    def fake_main(cfg, **kwargs):
        seen.update(cfg=cfg, **kwargs)
        return 23

    monkeypatch.setattr("src.auto_balance.main", fake_main)
    rc = cli._dispatch(["cli", command, "--label=demo", "--cap=9",
                        "--out=/tmp/ignored"], cfg=workspace.cfg)

    assert rc == 23
    assert seen == {
        "cfg": workspace.cfg,
        "label": "demo",
        "cap": 9,
        "out_dir": "/tmp/ignored",
    }


def test_missing_bucket_map_fails_without_writing(workspace, capsys, tmp_path):
    (workspace.analysis / "buckets.json").unlink()
    out = tmp_path / "should-not-exist"

    rc = main(workspace.cfg, cap=7, out_dir=str(out))

    assert rc == 1
    assert not out.exists()
    output = capsys.readouterr().out
    assert "bucket map not found" in output
    assert "run `analyze` first" in output


def test_main_writes_balanced_dataset_and_metadata(workspace, tmp_path, capsys):
    out = tmp_path / "balanced"

    rc = main(workspace.cfg, cap=7, out_dir=str(out), seed=123)

    assert rc == 0
    records = read_jsonl(out / "train.balanced.jsonl")
    sids = [r["session_id"] for r in records]
    assert len(sids) == len(set(sids)) == 6
    assert "drop-1" not in sids  # keep=False sessions are never sampled
    assert all(r["text"] == f"record for {r['session_id']}" for r in records)

    meta = json.loads((out / "balance-meta.json").read_text())
    assert meta["cap"] == 7
    assert meta["seed"] == 123
    assert meta["bucket_weights"] == BUCKET_WEIGHTS
    assert meta["source_stats"]["total"] == len(BUCKET_MAP)
    assert meta["source_stats"]["kept"] == 7
    assert meta["source_stats"]["dropped"] == 1
    assert meta["balanced_stats"] == {
        "total": 6,
        "by_bucket": {"debug": 2, "file-edit": 3, "reasoning": 1},
    }

    printed = capsys.readouterr().out
    assert "sampled 6 sessions across 3 buckets" in printed
    assert "wrote 6 sessions" in printed


def test_main_defaults_output_into_analysis_dir(workspace):
    rc = main(workspace.cfg, cap=7, seed=123)

    assert rc == 0
    default_out = workspace.analysis / "balanced"
    assert (default_out / "train.balanced.jsonl").exists()
    assert (default_out / "balance-meta.json").exists()


def test_main_is_deterministic_for_a_fixed_seed(workspace, tmp_path):
    first = tmp_path / "run-1"
    second = tmp_path / "run-2"

    assert main(workspace.cfg, cap=7, out_dir=str(first), seed=123) == 0
    assert main(workspace.cfg, cap=7, out_dir=str(second), seed=123) == 0

    assert (first / "train.balanced.jsonl").read_bytes() == (
        second / "train.balanced.jsonl").read_bytes()
    first_meta = json.loads((first / "balance-meta.json").read_text())
    second_meta = json.loads((second / "balance-meta.json").read_text())
    assert first_meta == second_meta


def test_main_respects_cap(workspace, tmp_path):
    small = tmp_path / "small"
    large = tmp_path / "large"

    assert main(workspace.cfg, cap=3, out_dir=str(small), seed=123) == 0
    assert main(workspace.cfg, cap=7, out_dir=str(large), seed=123) == 0

    small_meta = json.loads((small / "balance-meta.json").read_text())
    large_meta = json.loads((large / "balance-meta.json").read_text())
    assert small_meta["balanced_stats"]["total"] < large_meta["balanced_stats"]["total"]


def test_main_skips_sampled_sessions_absent_from_cleaned_dir(workspace, tmp_path):
    (workspace.cleaned / "debug-1.json").unlink()
    out = tmp_path / "partial"

    rc = main(workspace.cfg, cap=7, out_dir=str(out), seed=123)

    assert rc == 0
    meta = json.loads((out / "balance-meta.json").read_text())
    # 6 sessions were sampled but only 5 have records on disk.
    assert meta["balanced_stats"]["total"] == 5
    assert "debug-1" not in {r["session_id"] for r in read_jsonl(out / "train.balanced.jsonl")}


def test_main_handles_empty_bucket_map(workspace, tmp_path):
    (workspace.analysis / "buckets.json").write_text("{}")
    out = tmp_path / "empty"

    rc = main(workspace.cfg, cap=7, out_dir=str(out), seed=123)

    assert rc == 0
    assert (out / "train.balanced.jsonl").read_text() == ""
    meta = json.loads((out / "balance-meta.json").read_text())
    assert meta["source_stats"]["total"] == 0
    assert meta["balanced_stats"] == {"total": 0, "by_bucket": {}}
