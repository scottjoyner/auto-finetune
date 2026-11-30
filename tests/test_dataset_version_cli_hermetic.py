"""Hermetic coverage for ``src.dataset_version.main`` (the dataset-version CLI).

Every path the handler touches is rooted in pytest's ``tmp_path``: the dataset,
the analysis dir holding ``dataset-versions.json``, and restore targets. Config
paths are absolute, so ``Config.path()`` cannot fall back to the repository's
real ``data/`` tree. No network, GPU, model download or external service is
involved, and the module clock is replaced with a deterministic local fake so
version IDs and ordering are stable.
"""
from __future__ import annotations

import json
import shutil
import time as real_time
import types
from pathlib import Path

import pytest

from src import dataset_version as dv
from src.config import Config
from src.dataset_version import VERSIONS_FILE


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """Return (cfg, dataset_dir, versions_dir), all under tmp_path.

    ``dataset_version.time`` is swapped for a module-local fake (never the
    global ``time`` module, so pytest itself is unaffected): fixed ID stamps,
    strictly increasing creation times, and a readable list timestamp.
    """
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    analysis = tmp_path / "analysis"
    analysis.mkdir()

    ticks = iter(range(1, 1000))
    fake_time = types.SimpleNamespace(
        strftime=lambda fmt, *_: ("20260101-000000" if "%H%M%S" in fmt
                                  else "2026-01-01 00:00"),
        localtime=real_time.localtime,
        time=lambda: 1_700_000_000.0 + next(ticks),
    )
    monkeypatch.setattr(dv, "time", fake_time)

    cfg = Config(raw={"paths": {
        "dataset_dir": str(dataset),
        "analysis_dir": str(analysis),
    }})
    return cfg, dataset, analysis / "dataset-versions"


def _jsonl(*rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def _write_dataset(dataset: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = dataset / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _versions(versions_dir: Path) -> dict:
    return json.loads((versions_dir / VERSIONS_FILE).read_text())


def _create(cfg, *flags) -> int:
    return dv.main(cfg, ["cli", "dataset-version-create", *flags])


def _ids(versions_dir: Path) -> list[str]:
    return sorted(_versions(versions_dir))


# ── create ────────────────────────────────────────────────────────────────────

def test_create_defaults_and_persists_snapshot(cli_env, capsys):
    cfg, dataset, versions_dir = cli_env
    _write_dataset(dataset, {
        "train.jsonl": _jsonl({"text": "a"}, {"text": "b"}),
        "nested/notes.txt": "notes",
    })

    assert _create(cfg) == 0
    out = capsys.readouterr().out
    assert "[dataset-version] created v20260101-000000" in out
    assert "label: default" in out
    assert "examples: 2" in out
    assert "hash: " in out

    data = _versions(versions_dir)
    assert list(data) == ["v20260101-000000"]
    v = data["v20260101-000000"]
    assert v["label"] == "default"
    assert v["description"] is None
    assert v["tags"] is None
    assert v["num_examples"] == 2
    assert v["num_files"] == 2            # JSONL + notes.txt
    assert v["total_bytes"] == (dataset / "train.jsonl").stat().st_size + \
        (dataset / "nested/notes.txt").stat().st_size
    assert v["source_dir"] == str(dataset)
    assert v["parent_versions"] == []
    assert len(v["content_hash"]) == 64


def test_create_honours_label_and_description(cli_env, capsys):
    cfg, dataset, versions_dir = cli_env
    _write_dataset(dataset, {"train.jsonl": _jsonl({"text": "only"})})

    assert _create(cfg, "--label=nightly", "--description=after refactor") == 0
    assert "label: nightly" in capsys.readouterr().out

    v = _versions(versions_dir)["v20260101-000000"]
    assert v["label"] == "nightly"
    assert v["description"] == "after refactor"


def test_create_collision_adds_counter_suffix(cli_env, monkeypatch):
    cfg, dataset, versions_dir = cli_env
    # Same timestamp for both creates -> the while-loop must disambiguate.
    monkeypatch.setattr(dv.time, "strftime", lambda fmt, *_: "20260101-000000")

    assert _create(cfg, "--label=one") == 0
    assert _create(cfg, "--label=two") == 0

    assert _ids(versions_dir) == ["v20260101-000000", "v20260101-000000-1"]


# ── list ──────────────────────────────────────────────────────────────────────

def test_list_empty(cli_env, capsys):
    cfg, _, _ = cli_env
    assert dv.main(cfg, ["cli", "dataset-version-list"]) == 0
    assert "[dataset-version] no versions" in capsys.readouterr().out


def test_missing_command_defaults_to_list(cli_env, capsys):
    cfg, _, _ = cli_env
    assert dv.main(cfg, ["cli"]) == 0
    assert "[dataset-version] no versions" in capsys.readouterr().out


def test_list_filters_by_label_and_orders_newest_first(cli_env, capsys):
    cfg, dataset, versions_dir = cli_env
    _write_dataset(dataset, {"train.jsonl": _jsonl({"text": "x"})})

    assert _create(cfg, "--label=alpha") == 0
    assert _create(cfg, "--label=beta", "--description=beta note") == 0
    assert _create(cfg, "--label=alpha") == 0
    assert _ids(versions_dir) == [
        "v20260101-000000", "v20260101-000000-1", "v20260101-000000-2",
    ]

    assert dv.main(cfg, ["cli", "dataset-version-list"]) == 0
    out = capsys.readouterr().out
    header = "[dataset-version] 3 versions:"
    assert header in out
    listing = out[out.index(header):].splitlines()
    # Match whole IDs: "v...000000" is a prefix of "v...000000-1".
    def line_of(version_id):
        return next(i for i, line in enumerate(listing)
                    if line.startswith(f"  {version_id} ["))
    assert line_of("v20260101-000000-2") < line_of("v20260101-000000-1")
    assert line_of("v20260101-000000-1") < line_of("v20260101-000000")
    assert any("beta note" in line for line in listing)

    assert dv.main(cfg, ["cli", "dataset-version-list", "--label=alpha"]) == 0
    alpha_out = capsys.readouterr().out
    alpha_header = "[dataset-version] 2 versions:"
    assert alpha_header in alpha_out
    alpha_listing = alpha_out[alpha_out.index(alpha_header):]
    assert "v20260101-000000-1" not in alpha_listing
    assert "beta note" not in alpha_listing

    assert dv.main(cfg, ["cli", "dataset-version-list", "--label=missing"]) == 0
    assert "[dataset-version] no versions" in capsys.readouterr().out


def test_cli_persisted_versions_support_lookup_helpers(cli_env):
    cfg, dataset, versions_dir = cli_env
    _write_dataset(dataset, {"train.jsonl": _jsonl({"text": "x"})})
    assert _create(cfg, "--label=alpha") == 0
    assert _create(cfg, "--label=beta") == 0

    versioner = dv.DatasetVersioner(str(versions_dir))
    assert versioner.get_version("absent") is None
    assert versioner.get_version("v20260101-000000").label == "alpha"
    assert versioner.get_latest().version_id == "v20260101-000000-1"
    assert versioner.get_latest("alpha").version_id == "v20260101-000000"
    assert versioner.get_latest("absent") is None


# ── diff ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("flags", [
    [],
    ["--v1=v20260101-000000"],
    ["--v2=v20260101-000000"],
])
def test_diff_requires_both_ids(cli_env, capsys, flags):
    cfg, _, _ = cli_env
    assert dv.main(cfg, ["cli", "dataset-version-diff", *flags]) == 2
    assert "[error] dataset-version-diff requires --v1=<id> --v2=<id>" in \
        capsys.readouterr().out


def test_diff_unknown_version_fails_closed(cli_env, capsys):
    cfg, dataset, _ = cli_env
    _write_dataset(dataset, {"train.jsonl": _jsonl({"text": "x"})})
    assert _create(cfg) == 0

    assert dv.main(cfg, ["cli", "dataset-version-diff",
                         "--v1=absent", "--v2=v20260101-000000"]) == 1
    assert "[error] version not found" in capsys.readouterr().out


def test_diff_reports_content_and_example_delta(cli_env, capsys):
    cfg, dataset, versions_dir = cli_env
    _write_dataset(dataset, {"train.jsonl": _jsonl({"text": "one"})})
    assert _create(cfg, "--label=before") == 0

    _write_dataset(dataset, {"train.jsonl": _jsonl(
        {"text": "one"}, {"text": "two"}, {"text": "three"},
    )})
    assert _create(cfg, "--label=after") == 0
    ids = _ids(versions_dir)

    assert dv.main(cfg, ["cli", "dataset-version-diff",
                         f"--v1={ids[0]}", f"--v2={ids[1]}"]) == 0
    out = capsys.readouterr().out
    assert f"[dataset-version-diff] {ids[0]} vs {ids[1]}" in out
    assert "same_content: False" in out
    assert "examples: 1 -> 3 (+2)" in out
    assert "size: " in out and "MB ->" in out


def test_diff_unchanged_dataset_is_same_content(cli_env, capsys):
    cfg, dataset, versions_dir = cli_env
    _write_dataset(dataset, {"train.jsonl": _jsonl({"text": "same"})})
    assert _create(cfg, "--label=a") == 0
    assert _create(cfg, "--label=b") == 0
    ids = _ids(versions_dir)

    assert dv.main(cfg, ["cli", "dataset-version-diff",
                         f"--v1={ids[0]}", f"--v2={ids[1]}"]) == 0
    out = capsys.readouterr().out
    assert "same_content: True" in out
    assert "examples: 1 -> 1 (+0)" in out


# ── restore ───────────────────────────────────────────────────────────────────

def test_restore_requires_v2(cli_env, capsys):
    cfg, _, _ = cli_env
    assert dv.main(cfg, ["cli", "dataset-version-restore"]) == 2
    assert "[error] dataset-version-restore requires --v2=<id>" in \
        capsys.readouterr().out


def test_restore_unknown_version_fails_closed(cli_env, capsys):
    cfg, _, _ = cli_env
    assert dv.main(cfg, ["cli", "dataset-version-restore", "--v2=absent"]) == 1
    assert "[dataset-version] failed to restore absent" in capsys.readouterr().out


def test_restore_copies_nested_files_to_target(cli_env, capsys):
    cfg, dataset, versions_dir = cli_env
    # The snapshot's source is a subdir of the configured dataset root, so the
    # CLI's `restored-<id>` target is a sibling, not a path inside the source.
    source = dataset / "corpus"
    source.mkdir()
    files = {
        "train.jsonl": _jsonl({"text": "original"}),
        "nested/notes.txt": "keep me",
    }
    _write_dataset(source, files)
    snapshot_cfg = Config(raw={"paths": {
        "dataset_dir": str(source),
        "analysis_dir": cfg.path("analysis_dir"),
    }})
    assert dv.main(snapshot_cfg, ["cli", "dataset-version-create"]) == 0
    version_id = _ids(versions_dir)[0]

    # A version records source provenance (not a frozen copy), so restore
    # re-copies the source tree; assert the CLI places it at the right target,
    # including nested files.
    target = dataset / f"restored-{version_id}"
    assert dv.main(cfg, ["cli", "dataset-version-restore", f"--v2={version_id}"]) == 0
    assert f"[dataset-version] restored {version_id} to {target}" in \
        capsys.readouterr().out
    assert (target / "train.jsonl").read_text() == files["train.jsonl"]
    assert (target / "nested/notes.txt").read_text() == "keep me"


def test_restore_fails_when_source_dir_vanished(cli_env, capsys):
    cfg, dataset, versions_dir = cli_env
    _write_dataset(dataset, {"train.jsonl": _jsonl({"text": "gone"})})
    assert _create(cfg) == 0
    version_id = _ids(versions_dir)[0]

    shutil.rmtree(dataset)

    assert dv.main(cfg, ["cli", "dataset-version-restore", f"--v2={version_id}"]) == 1
    assert "[dataset-version] failed to restore" in capsys.readouterr().out


# ── usage ─────────────────────────────────────────────────────────────────────

def test_unknown_command_prints_usage(cli_env, capsys):
    cfg, _, _ = cli_env
    assert dv.main(cfg, ["cli", "dataset-version-bogus"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Commands:")
    assert "dataset-version-create --label=<name> [--description=<text>]" in out
    assert "dataset-version-list [--label=<name>]" in out
    assert "dataset-version-diff --v1=<id> --v2=<id>" in out
    assert "dataset-version-restore --v2=<id>" in out
