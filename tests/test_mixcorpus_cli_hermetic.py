"""Hermetic tests for the mixcorpus CLI entrypoint.

The CLI ``mix`` command lives in src.cli and drives src.mixcorpus. These tests
replace every collaborator (mix_corpus, benchmark_session_ids, verify_dataset,
config loading and the shared resource leases) with in-memory doubles, so flag
wiring, holdout verification and exit codes can be checked without touching
datasets, sidecars, lock files or any other host IO.
"""
from __future__ import annotations

import builtins
import io
import json
from contextlib import nullcontext

import pytest

from conftest import make_cfg

import src.analyze as AN
import src.cli as cli
import src.format_dataset as FD
import src.locking as LOCK
import src.mixcorpus as MC

DS = "/virtual/datasets"


@pytest.fixture
def cfg():
    """A config pointing at paths that deliberately do not exist on disk."""
    return make_cfg(paths={"dataset_dir": DS, "lock_dir": "/virtual/locks"})


@pytest.fixture
def spies(monkeypatch):
    """Record CLI collaborator calls; return the shared call log."""
    calls = {"mix": [], "sessions": [], "verify": []}

    def fake_mix(tool, out, general, **kwargs):
        calls["mix"].append({"tool": tool, "out": out, "general": general, **kwargs})
        return (7, 3)

    def fake_sessions(path):
        calls["sessions"].append(path)
        return {"held-1", "held-2"}

    def fake_verify(out, exclude):
        calls["verify"].append((out, set(exclude)))
        return {"status": "clean", "n_rows": 10, "n_sessions": 2, "leaked": []}

    monkeypatch.setattr(MC, "mix_corpus", fake_mix)
    monkeypatch.setattr(AN, "benchmark_session_ids", fake_sessions)
    monkeypatch.setattr(FD, "verify_dataset", fake_verify)
    return calls


@pytest.fixture
def no_host_io(monkeypatch):
    """Fail the test if the CLI tries to open a real file."""
    def forbidden_open(path, *args, **kwargs):
        raise AssertionError(f"unexpected real file IO: {path!r}")

    monkeypatch.setattr(builtins, "open", forbidden_open)


# --- dispatch defaults ------------------------------------------------------

def test_mix_defaults_wire_paths_ratio_seed_and_holdout(cfg, spies, capsys,
                                                        no_host_io):
    assert cli._dispatch(["cli", "mix"], cfg=cfg) == 0
    assert spies["mix"] == [{
        "tool": f"{DS}/train.combined.jsonl",
        "out": f"{DS}/train.mixed.jsonl",
        "general": [f"{DS}/general-norobots.jsonl"],
        "general_ratio": 0.35,
        "seed": 42,
        "exclude": {"held-1", "held-2"},
    }]
    assert spies["sessions"] == ["eval/tasks/auto-verified.jsonl"]
    assert spies["verify"] == [(f"{DS}/train.mixed.jsonl",
                                {"held-1", "held-2"})]
    assert "[mixcorpus] holdout verify: clean (10 rows / 2 sessions)" in (
        capsys.readouterr().out)


# --- explicit flags ---------------------------------------------------------

def test_mix_explicit_flags_are_forwarded(cfg, spies, no_host_io):
    rc = cli._dispatch([
        "cli", "mix",
        "--tool=/virtual/tool.jsonl",
        "--out=/virtual/out.jsonl",
        "--general=/virtual/a.jsonl, /virtual/b.jsonl,,/virtual/c.jsonl",
        "--general-ratio=0.25",
        "--seed=7",
        "--holdout=/virtual/bench.jsonl",
    ], cfg=cfg)
    assert rc == 0
    assert spies["mix"] == [{
        "tool": "/virtual/tool.jsonl",
        "out": "/virtual/out.jsonl",
        "general": ["/virtual/a.jsonl", "/virtual/b.jsonl", "/virtual/c.jsonl"],
        "general_ratio": 0.25,
        "seed": 7,
        "exclude": {"held-1", "held-2"},
    }]
    assert spies["sessions"] == ["/virtual/bench.jsonl"]
    assert spies["verify"] == [("/virtual/out.jsonl", {"held-1", "held-2"})]


# --- holdout on/off ---------------------------------------------------------

def test_mix_no_holdout_flag_skips_lookup_and_verify(cfg, spies, capsys,
                                                     no_host_io):
    assert cli._dispatch(["cli", "mix", "--no-holdout=1"], cfg=cfg) == 0
    assert spies["mix"][0]["exclude"] == set()
    assert spies["sessions"] == []
    assert spies["verify"] == []
    assert "holdout verify" not in capsys.readouterr().out


def test_mix_empty_holdout_skips_verify(cfg, spies, monkeypatch, no_host_io):
    monkeypatch.setattr(AN, "benchmark_session_ids", lambda path: set())
    assert cli._dispatch(["cli", "mix"], cfg=cfg) == 0
    assert spies["mix"][0]["exclude"] == set()
    assert spies["verify"] == []


def test_mix_any_other_no_holdout_value_keeps_holdout(cfg, spies, no_host_io):
    """Only the exact value ``1`` opts out of the benchmark holdout."""
    assert cli._dispatch(["cli", "mix", "--no-holdout=0"], cfg=cfg) == 0
    assert spies["mix"][0]["exclude"] == {"held-1", "held-2"}
    assert len(spies["verify"]) == 1


# --- verification result branches ------------------------------------------

def test_mix_contaminated_holdout_returns_three_and_reports_leaks(
        cfg, spies, monkeypatch, capsys, no_host_io):
    leaked = [f"leak-{i}" for i in range(12)]
    monkeypatch.setattr(FD, "verify_dataset", lambda out, exclude: {
        "status": "contaminated", "n_rows": 20, "n_sessions": 3, "leaked": leaked,
    })
    assert cli._dispatch(["cli", "mix"], cfg=cfg) == 3
    text = capsys.readouterr().out
    assert "[mixcorpus] holdout verify: contaminated (20 rows / 3 sessions)" in text
    for i in range(10):
        assert f"  LEAK leak-{i}\n" in text
    assert "leak-10" not in text and "leak-11" not in text  # capped at 10


def test_mix_non_clean_non_contaminated_status_still_succeeds(
        cfg, spies, monkeypatch, capsys, no_host_io):
    monkeypatch.setattr(FD, "verify_dataset", lambda out, exclude: {
        "status": "warning", "n_rows": 10, "n_sessions": 2, "leaked": [],
    })
    assert cli._dispatch(["cli", "mix"], cfg=cfg) == 0
    assert "holdout verify: warning" in capsys.readouterr().out


# --- public main() entrypoint -----------------------------------------------

def test_main_mix_runs_without_host_io(cfg, spies, monkeypatch, no_host_io):
    """cli.main() dispatches mix under leases without reading/writing files."""
    monkeypatch.setattr(cli, "load", lambda *a, **k: cfg)
    monkeypatch.setattr(LOCK, "command_resources", lambda *a, **k: [])
    monkeypatch.setattr(LOCK, "command_leases", lambda *a, **k: nullcontext())

    assert cli.main(["cli", "mix", "--tool=/virtual/tool.jsonl"]) == 0
    assert spies["mix"][0]["tool"] == "/virtual/tool.jsonl"
    assert spies["mix"][0]["out"] == f"{DS}/train.mixed.jsonl"
    assert len(spies["verify"]) == 1


# --- the module entrypoint itself, fully mocked IO -------------------------

def test_mix_corpus_blend_uses_only_mocked_io(monkeypatch, capsys):
    """mix_corpus works against in-memory files; no real open()/rename."""
    def jsonl(rows):
        return "".join(json.dumps(r) + "\n" for r in rows)

    files = {
        "tool.jsonl": jsonl([{"c": f"t{i}"} for i in range(4)]),
        "gen.jsonl": jsonl([{"c": f"g{i}"} for i in range(4)]),
    }
    sids = {"tool.jsonl": [f"t{i}" for i in range(4)],
            "gen.jsonl": [f"g{i}" for i in range(4)]}
    writes = {}
    written_sids = {}
    renamed = []

    class Sink(io.StringIO):
        def close(self):
            writes[self.path] = self.getvalue()
            super().close()

    def sink_open(path, mode="r", *args, **kwargs):
        if "w" in mode:
            sink = Sink()
            sink.path = path
            return sink
        return io.StringIO(files[path])

    def fake_replace(src, dst):
        renamed.append((src, dst))
        writes[dst] = writes.pop(src)

    monkeypatch.setattr(MC, "open", sink_open, raising=False)
    monkeypatch.setattr(MC.os, "replace", fake_replace)
    monkeypatch.setattr(FD, "read_provenance", lambda path: sids.get(path))
    monkeypatch.setattr(
        FD, "write_provenance",
        lambda path, rows: written_sids.__setitem__(path, list(rows)),
    )

    assert MC.mix_corpus("tool.jsonl", "out.jsonl", ["gen.jsonl"],
                         general_ratio=0.5, seed=1) == (4, 4)
    rows = [json.loads(line) for line in writes["out.jsonl"].splitlines()]
    assert len(rows) == 8
    assert {r["c"] for r in rows} == {f"t{i}" for i in range(4)} | {
        f"g{i}" for i in range(4)}
    assert set(written_sids["out.jsonl"]) == {r["c"] for r in rows}
    assert renamed == [("out.jsonl.tmp", "out.jsonl")]
    assert "[mix] 4 tool + 4 general" in capsys.readouterr().out
