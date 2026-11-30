"""Hermetic coverage for the ``clean`` CLI entry point.

``src.clean.main`` is the function behind ``python -m src.cli clean``. Every
filesystem call it makes (``listdir``/``isdir``/``makedirs``/``open`` plus the
``atomic_write_json`` helper) is mocked here, so production ``data/`` paths are
never read or written. Fake paths live under a scratch TMPDIR on the data mount
(never /tmp), keeping parallel CI slices isolated.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from conftest import make_cfg

import src.clean as clean
import src.cli as cli
from src.config import SCRATCH_ROOT

SLICE = "clean-main-cli-138"


@pytest.fixture
def scratch_tmpdir(monkeypatch):
    """Per-test scratch dir honoring $TMPDIR, else the data-mount scratch root."""
    base = Path(os.environ.get("TMPDIR") or SCRATCH_ROOT)
    base.mkdir(parents=True, exist_ok=True)
    d = base / f"{SLICE}-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TMPDIR", str(d))
    return d


@pytest.fixture
def fake_clean_fs(scratch_tmpdir, monkeypatch):
    """Mock all IO used by src.clean; record operations, touch no real disk."""
    state = {
        "dirs": {},       # path -> list of entry names
        "files": {},      # path -> decoded JSON record
        "writes": [],     # [(path, object)] passed to atomic_write_json
        "makedirs": [],   # paths passed to os.makedirs
        "opened": [],     # paths passed to open()
    }

    def fake_listdir(path):
        return list(state["dirs"].get(str(path), []))

    def fake_isdir(path):
        return str(path) in state["dirs"]

    def fake_makedirs(path, exist_ok=False):
        state["makedirs"].append(str(path))
        state["dirs"].setdefault(str(path), [])

    def fake_open(path, *args, **kwargs):
        state["opened"].append(str(path))
        key = str(path)
        if key not in state["files"]:
            raise FileNotFoundError(key)
        return io.StringIO(json.dumps(state["files"][key]))

    def fake_write(path, obj):
        state["writes"].append((str(path), obj))

    monkeypatch.setattr(clean.os, "listdir", fake_listdir)
    monkeypatch.setattr(clean.os.path, "isdir", fake_isdir)
    monkeypatch.setattr(clean.os, "makedirs", fake_makedirs)
    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(clean, "atomic_write_json", fake_write)
    return state


def _cfg(scratch_tmpdir, **clean_overrides):
    return make_cfg(
        paths={
            "raw_dir": str(scratch_tmpdir / "raw"),
            "cleaned_dir": str(scratch_tmpdir / "cleaned"),
            "dataset_dir": str(scratch_tmpdir / "datasets"),
        },
        clean=clean_overrides,
    )


def _session(sid, text="hello"):
    """A minimal valid two-message session (as produced by extract)."""
    return {
        "source": "opencode",
        "session_id": sid,
        "messages": [
            {"role": "user", "parts": [{"type": "text", "text": text}]},
            {"role": "assistant", "parts": [{"type": "text", "text": "ok"}]},
        ],
    }


def _reasoning_session(sid="thinker"):
    return {
        "source": "hermes",
        "session_id": sid,
        "messages": [
            {"role": "user", "parts": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "parts": [
                {"type": "reasoning", "text": "internal"},
                {"type": "text", "text": "answer"},
            ]},
        ],
    }


def test_main_no_label_cleans_flat_files_and_subdirs(fake_clean_fs, scratch_tmpdir, capsys):
    st = fake_clean_fs
    raw = str(scratch_tmpdir / "raw")
    cleaned = str(scratch_tmpdir / "cleaned")
    opencode = os.path.join(raw, "opencode")
    hermes = os.path.join(raw, "hermes")
    orphan = os.path.join(raw, "orphan")

    st["dirs"][raw] = ["flat.json", "notes.txt", "opencode", "hermes", "orphan"]
    st["files"][os.path.join(raw, "flat.json")] = _session("flat")
    st["dirs"][opencode] = ["a.json"]
    st["files"][os.path.join(opencode, "a.json")] = _session("a")
    st["dirs"][hermes] = ["b.json"]
    st["files"][os.path.join(hermes, "b.json")] = _session("b")
    st["dirs"][orphan] = []  # directory with no JSON -> 0 writes

    written = clean.main(_cfg(scratch_tmpdir))

    assert written == 3
    assert {p for p, _ in st["writes"]} == {
        os.path.join(cleaned, "flat.json"),
        os.path.join(cleaned, "opencode", "a.json"),
        os.path.join(cleaned, "hermes", "b.json"),
    }
    assert cleaned in st["makedirs"]
    assert os.path.join(cleaned, "opencode") in st["makedirs"]
    assert os.path.join(cleaned, "hermes") in st["makedirs"]
    assert os.path.join(raw, "notes.txt") not in st["opened"]
    assert f"wrote 1 cleaned sessions to {cleaned}" in capsys.readouterr().out
    # Hermetic: nothing was actually created on disk inside scratch.
    assert not any(scratch_tmpdir.rglob("*.json"))


def test_main_label_cleans_only_named_subdir(fake_clean_fs, scratch_tmpdir):
    st = fake_clean_fs
    raw = str(scratch_tmpdir / "raw")
    cleaned = str(scratch_tmpdir / "cleaned")
    opencode = os.path.join(raw, "opencode")
    hermes = os.path.join(raw, "hermes")

    st["dirs"][raw] = ["opencode", "hermes"]
    st["dirs"][opencode] = ["a.json"]
    st["files"][os.path.join(opencode, "a.json")] = _session("a")
    st["dirs"][hermes] = ["b.json"]
    st["files"][os.path.join(hermes, "b.json")] = _session("b")

    written = clean.main(_cfg(scratch_tmpdir), label="opencode")

    assert written == 1
    assert {p for p, _ in st["writes"]} == {os.path.join(cleaned, "opencode", "a.json")}
    assert os.path.join(cleaned, "opencode") in st["makedirs"]
    assert os.path.join(cleaned, "hermes") not in st["makedirs"]
    assert os.path.join(hermes, "b.json") not in st["opened"]


def test_main_keep_reasoning_without_label_targets_hermes_reasoning(fake_clean_fs,
                                                                   scratch_tmpdir):
    st = fake_clean_fs
    raw = str(scratch_tmpdir / "raw")
    dst = str(scratch_tmpdir / "cleaned" / "hermes-reasoning")

    st["dirs"][raw] = ["r.json"]
    st["files"][os.path.join(raw, "r.json")] = _reasoning_session()

    written = clean.main(_cfg(scratch_tmpdir), keep_reasoning=True)

    assert written == 1
    path, obj = st["writes"][0]
    assert path == os.path.join(dst, "r.json")
    assert any(p["type"] == "reasoning" for p in obj["messages"][1]["parts"])
    assert dst in st["makedirs"]
    assert not (scratch_tmpdir / "cleaned" / "hermes-reasoning").exists()


def test_main_label_wins_over_keep_reasoning(fake_clean_fs, scratch_tmpdir):
    st = fake_clean_fs
    raw = str(scratch_tmpdir / "raw")
    cleaned = str(scratch_tmpdir / "cleaned")
    opencode = os.path.join(raw, "opencode")

    st["dirs"][raw] = ["opencode"]
    st["dirs"][opencode] = ["a.json"]
    st["files"][os.path.join(opencode, "a.json")] = _reasoning_session()

    written = clean.main(_cfg(scratch_tmpdir), label="opencode", keep_reasoning=True)

    assert written == 1
    assert st["writes"][0][0] == os.path.join(cleaned, "opencode", "a.json")
    assert any(p["type"] == "reasoning" for p in st["writes"][0][1]["messages"][1]["parts"])


def test_main_dedupes_identical_sessions(fake_clean_fs, scratch_tmpdir):
    st = fake_clean_fs
    raw = str(scratch_tmpdir / "raw")
    st["dirs"][raw] = ["a.json", "b.json"]
    st["files"][os.path.join(raw, "a.json")] = _session("same")
    st["files"][os.path.join(raw, "b.json")] = _session("same")

    written = clean.main(_cfg(scratch_tmpdir))

    assert written == 1
    assert len(st["writes"]) == 1


def test_main_dedupe_can_be_disabled(fake_clean_fs, scratch_tmpdir):
    st = fake_clean_fs
    raw = str(scratch_tmpdir / "raw")
    st["dirs"][raw] = ["a.json", "b.json"]
    st["files"][os.path.join(raw, "a.json")] = _session("same")
    st["files"][os.path.join(raw, "b.json")] = _session("same")

    written = clean.main(_cfg(scratch_tmpdir, dedupe=False))

    assert written == 2
    assert len(st["writes"]) == 2


def test_main_skips_invalid_sessions(fake_clean_fs, scratch_tmpdir):
    st = fake_clean_fs
    raw = str(scratch_tmpdir / "raw")
    cleaned = str(scratch_tmpdir / "cleaned")
    st["dirs"][raw] = ["bad.json", "good.json"]
    st["files"][os.path.join(raw, "bad.json")] = {
        "messages": [{"role": "user", "parts": [{"type": "text", "text": "only one"}]}]
    }
    st["files"][os.path.join(raw, "good.json")] = _session("good")

    written = clean.main(_cfg(scratch_tmpdir))

    assert written == 1
    assert {p for p, _ in st["writes"]} == {os.path.join(cleaned, "good.json")}


@pytest.mark.parametrize(
    ("argv", "expected_label", "expected_reasoning"),
    [
        (["cli", "clean"], None, False),
        (["cli", "clean", "--label=hermes"], "hermes", False),
        (["cli", "clean", "--keep-reasoning"], None, True),
        (["cli", "clean", "--label=hermes", "--keep-reasoning"], "hermes", True),
    ],
)
def test_cli_dispatch_forwards_flags_to_clean(scratch_tmpdir, monkeypatch, capsys,
                                              argv, expected_label, expected_reasoning):
    calls = []

    def fake_main(cfg, label=None, keep_reasoning=False):
        calls.append((cfg, label, keep_reasoning))
        return 7

    monkeypatch.setattr(clean, "main", fake_main)
    cfg = _cfg(scratch_tmpdir)

    assert cli._dispatch(argv, cfg=cfg) == 0
    assert calls == [(cfg, expected_label, expected_reasoning)]
    assert "[clean] wrote 7 sessions" in capsys.readouterr().out
