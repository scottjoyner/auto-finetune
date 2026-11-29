"""Hermetic tests for the pure/deterministic helpers in :mod:`src.manifest`.

Every fixture is either an in-memory value or a file under pytest's ``tmp_path``.
Nothing here reads the real repository's git state, the process environment, the
wall clock, a GPU, a DB, or the network: the two helpers with external boundaries
(``_git`` and ``_environment``) are driven through injected fakes/patched module
attributes, and the file-walking helpers only ever see temporary files. This
file complements ``tests/test_manifest.py``, which covers the end-to-end
``build_manifest``/``write_manifest`` happy path.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from src import manifest as M


def _fake_run(responses):
    """Return a subprocess.run stand-in yielding (rc, stdout, stderr) triples."""
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        rc, out, err = responses[len(calls) - 1]
        return subprocess.CompletedProcess(args, rc, out, err)

    return run, calls


# --------------------------------------------------------------------------- #
# _file_sha256
# --------------------------------------------------------------------------- #

def test_file_sha256_matches_hashlib(tmp_path):
    payload = b"hello\0world\n"
    blob = tmp_path / "blob.bin"
    blob.write_bytes(payload)
    assert M._file_sha256(blob) == hashlib.sha256(payload).hexdigest()


def test_file_sha256_reads_in_chunks_and_is_content_sensitive(tmp_path):
    # 300 * 4096 = 1.2 MiB, forcing the 1 MiB read loop to run more than once.
    payload = b"".join(bytes([i % 256]) * 4096 for i in range(300))
    blob = tmp_path / "big.bin"
    blob.write_bytes(payload)
    assert M._file_sha256(blob) == hashlib.sha256(payload).hexdigest()
    assert M._file_sha256(blob) == M._file_sha256(blob)
    blob.write_bytes(payload[::-1])
    assert M._file_sha256(blob) != hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# _tree_files
# --------------------------------------------------------------------------- #

def test_tree_files_sorts_by_relative_posix_path_and_drops_cache_dirs(tmp_path):
    for rel in (
        "b/z.txt", "a.txt", "b/a.txt",
        ".git/config", ".pytest_cache/v/cache/lastfailed", "__pycache__/x.pyc",
    ):
        item = tmp_path / rel
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text(rel)
    (tmp_path / "empty-dir").mkdir()

    got = M._tree_files(tmp_path)
    assert [item.relative_to(tmp_path).as_posix() for item in got] == [
        "a.txt", "b/a.txt", "b/z.txt",
    ]


def test_tree_files_empty_tree_and_excluded_file_names(tmp_path):
    assert M._tree_files(tmp_path) == []
    (tmp_path / ".git").write_text("a file, not a directory")
    (tmp_path / "keep.txt").write_text("x")
    assert [item.name for item in M._tree_files(tmp_path)] == ["keep.txt"]


# --------------------------------------------------------------------------- #
# hash_path
# --------------------------------------------------------------------------- #

def test_hash_path_file_entry_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sample = tmp_path / "sample.txt"
    sample.write_bytes(b"abc")

    assert M.hash_path("sample.txt") == {
        "path": str(sample.resolve()),
        "kind": "file",
        "sha256": hashlib.sha256(b"abc").hexdigest(),
        "size_bytes": 3,
        "files": 1,
    }


def test_hash_path_directory_digest_contract(tmp_path):
    tree = tmp_path / "tree"
    (tree / "b").mkdir(parents=True)
    (tree / "a.txt").write_bytes(b"one")
    (tree / "b" / "two.txt").write_bytes(b"two")
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__" / "ignored.pyc").write_bytes(b"ignored")

    first = hashlib.sha256(b"one").hexdigest()
    second = hashlib.sha256(b"two").hexdigest()
    expected = hashlib.sha256(
        f"a.txt\0{first}\nb/two.txt\0{second}\n".encode()
    ).hexdigest()

    assert M.hash_path(tree) == {
        "path": str(tree.resolve()),
        "kind": "directory",
        "sha256": expected,
        "size_bytes": 6,
        "files": 2,
    }


def test_hash_path_directory_digest_independent_of_location_and_creation_order(tmp_path):
    def build(root, names):
        root.mkdir(parents=True)
        for name in names:
            item = root / name
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_text(name)
        return root

    a = build(tmp_path / "a", ["z.txt", "sub/y.txt", "x.txt"])
    b = build(tmp_path / "b", ["x.txt", "sub/y.txt", "z.txt"])
    assert M.hash_path(a)["sha256"] == M.hash_path(b)["sha256"]

    (b / "x.txt").write_text("changed")
    assert M.hash_path(a)["sha256"] != M.hash_path(b)["sha256"]


def test_hash_path_nonexistent_paths_and_identifiers(tmp_path):
    # Anything that is neither a local file nor a directory falls through to
    # the identifier branch: the provisional "missing" kind is never returned.
    missing = tmp_path / "nope.bin"
    assert M.hash_path(missing) == {
        "path": str(missing),
        "kind": "identifier",
        "sha256": hashlib.sha256(str(missing).encode()).hexdigest(),
        "size_bytes": 0,
        "files": 0,
    }
    # A missing *relative* path is kept verbatim rather than resolved.
    relative = "does/not/exist"
    assert M.hash_path(relative)["path"] == relative

    for ident in ("org/model:tag", "modèle/δ:tag"):
        assert M.hash_path(ident) == {
            "path": ident,
            "kind": "identifier",
            "sha256": hashlib.sha256(ident.encode()).hexdigest(),
            "size_bytes": 0,
            "files": 0,
        }


def test_hash_path_identifier_hash_uses_the_raw_text_not_the_pathlib_form():
    # pathlib collapses "//" for the "path" field, while the digest is of the
    # original string, so remote identifiers remain reproducible byte-for-byte.
    ident = "hf://org/model:tag"
    entry = M.hash_path(ident)
    assert entry["path"] == "hf:/org/model:tag"
    assert entry["sha256"] == hashlib.sha256(ident.encode()).hexdigest()


# --------------------------------------------------------------------------- #
# _entries
# --------------------------------------------------------------------------- #

def test_entries_maps_in_order_and_consumes_iterables(tmp_path):
    first = tmp_path / "a.txt"
    first.write_text("a")
    second = tmp_path / "b.txt"
    second.write_text("b")

    out = M._entries(iter([second, "org/model:tag", first]))
    assert [entry["path"] for entry in out] == [
        str(second), "org/model:tag", str(first),
    ]
    assert [entry["kind"] for entry in out] == ["file", "identifier", "file"]
    assert M._entries([]) == []


# --------------------------------------------------------------------------- #
# _git -- no real git subprocess is spawned
# --------------------------------------------------------------------------- #

def test_git_happy_path_and_exact_argv(monkeypatch, tmp_path):
    fake, calls = _fake_run([
        (0, "deadbeef\n", ""),
        (0, " M tracked.py\n?? new.py\n", ""),
        (0, "feature/x\n", ""),
    ])
    monkeypatch.setattr(M.subprocess, "run", fake)

    assert M._git(tmp_path) == {
        "revision": "deadbeef",
        "branch": "feature/x",
        "status": "M tracked.py\n?? new.py",  # .strip() removes the leading space
        "dirty": True,
        "error": None,
    }
    assert [call[0] for call in calls] == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        ["git", "branch", "--show-current"],
    ]
    assert all(call[1] == {
        "cwd": tmp_path, "text": True, "capture_output": True, "check": False,
    } for call in calls)


def test_git_clean_status_and_stderr_fallback(monkeypatch, tmp_path):
    fake, _ = _fake_run([
        (0, "abc\n", ""),
        (0, "  \n", ""),
        (0, "", "warning: detached head\n"),
    ])
    monkeypatch.setattr(M.subprocess, "run", fake)

    assert M._git(tmp_path) == {
        "revision": "abc",
        "branch": "warning: detached head",  # stdout.strip() or stderr.strip()
        "status": "",
        "dirty": False,
        "error": None,
    }


def test_git_failure_modes(monkeypatch, tmp_path):
    # rev-parse fails: revision is None, but error carries its stderr message.
    fake, _ = _fake_run([
        (128, "", "fatal: not a git repo\n"), (0, "", ""), (0, "main\n", ""),
    ])
    monkeypatch.setattr(M.subprocess, "run", fake)
    assert M._git(tmp_path) == {
        "revision": None, "branch": "main",
        "status": "", "dirty": False, "error": "fatal: not a git repo",
    }

    # status fails: status/dirty become None; error still mirrors revision.
    fake, _ = _fake_run([
        (0, "deadbeef\n", ""), (1, "", "status broke\n"), (0, "main\n", ""),
    ])
    monkeypatch.setattr(M.subprocess, "run", fake)
    assert M._git(tmp_path) == {
        "revision": "deadbeef", "branch": "main",
        "status": None, "dirty": None, "error": "deadbeef",
    }

    # A branch failure alone leaves error at None.
    fake, _ = _fake_run([
        (0, "deadbeef\n", ""), (0, "", ""), (128, "", "no branch\n"),
    ])
    monkeypatch.setattr(M.subprocess, "run", fake)
    out = M._git(tmp_path)
    assert out["branch"] is None and out["error"] is None
    assert out["revision"] == "deadbeef" and out["dirty"] is False


# --------------------------------------------------------------------------- #
# _environment
# --------------------------------------------------------------------------- #

def test_environment_filters_allows_redacts_and_sorts(monkeypatch):
    monkeypatch.setattr(sys, "version", "3.14.0 (hermetic)")
    monkeypatch.setattr(platform, "platform", lambda: "Linux-TEST")
    environ = {
        "HF_TOKEN": "hf-secret",
        "CUDA_VISIBLE_DEVICES": "0",
        "ROCM_API_KEY": "key",
        "SLURM_SECRET_X": "s",
        "TRANSFORMERS_VERBOSITY": "warn",
        "HIP_PATH": "/hip",
        "HSA_OVERRIDE": "1",
        "PYTHONPATH": "/p",
        "VIRTUAL_ENV": "/venv",
        "CONDA_PREFIX": "/conda",
        "HOSTNAME": "box",
        "PATH": "/bin",
        "HOME": "/home",
        "LANG": "C",
        "hf_token": "lowercase-not-allowlisted",
    }

    out = M._environment(environ)
    assert out == {
        "CONDA_PREFIX": "/conda",
        "CUDA_VISIBLE_DEVICES": "0",
        "HF_TOKEN": "<redacted>",
        "HIP_PATH": "/hip",
        "HOSTNAME": "box",
        "HSA_OVERRIDE": "1",
        "PATH": "/bin",
        "PYTHONPATH": "/p",
        "ROCM_API_KEY": "<redacted>",
        "SLURM_SECRET_X": "<redacted>",
        "TRANSFORMERS_VERBOSITY": "warn",
        "VIRTUAL_ENV": "/venv",
        "python": "3.14.0 (hermetic)",
        "platform": "Linux-TEST",
    }
    assert list(out)[:-2] == [
        "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES", "HF_TOKEN", "HIP_PATH",
        "HOSTNAME", "HSA_OVERRIDE", "PATH", "PYTHONPATH", "ROCM_API_KEY",
        "SLURM_SECRET_X", "TRANSFORMERS_VERBOSITY", "VIRTUAL_ENV",
    ]
    # The caller's mapping is never mutated.
    assert environ["HF_TOKEN"] == "hf-secret"


@pytest.mark.parametrize("key", [
    "HF_TOKEN", "HF_ACCESS_TOKEN", "CUDA_API_KEY", "ROCM_PASSWD",
    "SLURM_MYSECRET", "HIP_CREDENTIAL",
])
def test_environment_redacts_any_secret_marker_in_an_allowlisted_key(monkeypatch, key):
    monkeypatch.setattr(sys, "version", "V")
    monkeypatch.setattr(platform, "platform", lambda: "P")
    assert M._environment({key: "super-secret"})[key] == "<redacted>"


def test_environment_prefix_match_is_case_sensitive(monkeypatch):
    monkeypatch.setattr(sys, "version", "V")
    monkeypatch.setattr(platform, "platform", lambda: "P")
    out = M._environment({
        "cuda_visible_devices": "0", "hf_TOKEN": "x", "CUDA_VISIBLE_DEVICES": "1",
    })
    assert out == {
        "CUDA_VISIBLE_DEVICES": "1", "python": "V", "platform": "P",
    }


def test_environment_none_reads_a_patched_os_environ(monkeypatch):
    monkeypatch.setattr(sys, "version", "V")
    monkeypatch.setattr(platform, "platform", lambda: "P")
    fake_env = {"PATH": "/fake", "HF_TOKEN": "t", "UNRELATED": "u"}
    monkeypatch.setattr(os, "environ", fake_env)

    assert M._environment(None) == {
        "HF_TOKEN": "<redacted>", "PATH": "/fake",
        "python": "V", "platform": "P",
    }
    assert fake_env == {"PATH": "/fake", "HF_TOKEN": "t", "UNRELATED": "u"}


# --------------------------------------------------------------------------- #
# _trainer
# --------------------------------------------------------------------------- #

def test_trainer_collects_state_data_and_log_history_in_order(tmp_path):
    first = tmp_path / "state1.json"
    first.write_text(json.dumps({"global_step": 1, "log_history": [
        {"loss": 1.0}, {"loss": 0.9},
    ]}))
    second = tmp_path / "state2.json"
    second.write_text(json.dumps({"global_step": 2, "log_history": [{"loss": 0.8}]}))

    out = M._trainer([first, second], [])
    assert [state["data"]["global_step"] for state in out["states"]] == [1, 2]
    assert out["states"][0]["kind"] == "file" and out["states"][0]["sha256"]
    assert out["log_history"] == [
        {"loss": 1.0}, {"loss": 0.9}, {"loss": 0.8},
    ]
    assert out["log_files"] == []


def test_trainer_state_edge_cases(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    array = tmp_path / "array.json"
    array.write_text("[1, 2]")
    weird = tmp_path / "weird.json"
    weird.write_text(json.dumps({"log_history": "not a list"}))
    missing = tmp_path / "missing.json"

    out = M._trainer([bad, array, weird, missing], [])
    assert [state["data"] for state in out["states"]] == [
        None, [1, 2], {"log_history": "not a list"}, None,
    ]
    assert out["states"][3]["kind"] == "identifier"  # nonexistent path
    assert out["log_history"] == []


def test_trainer_log_file_tail_is_last_200_lines(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("\n".join(f"line {i}" for i in range(205)) + "\n")

    out = M._trainer([], [log])
    entry = out["log_files"][0]
    assert entry["kind"] == "file" and entry["sha256"]
    assert entry["tail"] == [f"line {i}" for i in range(5, 205)]
    assert len(entry["tail"]) == 200


def test_trainer_log_file_missing_has_no_tail(tmp_path):
    out = M._trainer([], [tmp_path / "missing.log"])
    assert out["log_files"][0]["kind"] == "identifier"
    assert "tail" not in out["log_files"][0]


def test_trainer_log_file_read_error_sets_tail_none(monkeypatch, tmp_path):
    log = tmp_path / "unreadable.log"
    log.write_text("x")
    real_read_text = Path.read_text

    def boom(self, *args, **kwargs):
        if self == log:
            raise OSError("permission denied")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", boom)
    out = M._trainer([], [log])
    assert out["log_files"][0]["tail"] is None


def test_trainer_log_file_replaces_invalid_utf8(tmp_path):
    log = tmp_path / "noisy.log"
    log.write_bytes(b"before\n\xffafter\n")
    out = M._trainer([], [log])
    assert out["log_files"][0]["tail"] == ["before", "\ufffdafter"]


# --------------------------------------------------------------------------- #
# _contamination -- audit boundary is injected
# --------------------------------------------------------------------------- #

def test_contamination_requires_both_paths(tmp_path):
    present = tmp_path / "train.jsonl"
    for train, bench in ((None, None), (present, None), (None, present)):
        assert M._contamination(train, bench) == {
            "status": "not_checked",
            "reason": "both train and benchmark paths are required",
        }


def test_contamination_delegates_to_audit_with_string_paths(monkeypatch, tmp_path):
    train, bench = tmp_path / "train.jsonl", tmp_path / "bench.jsonl"
    seen = {}

    def fake_load(path):
        seen.setdefault("loads", []).append(path)
        return [{"id": path}]

    def fake_leakage(train_rows, bench_rows):
        seen["rows"] = (train_rows, bench_rows)
        return {"status": "clean"}

    monkeypatch.setattr(M, "_load_jsonl", fake_load)
    monkeypatch.setattr(M, "audit_leakage", fake_leakage)

    assert M._contamination(train, bench) == {"status": "clean"}
    assert seen["loads"] == [str(train), str(bench)]
    assert seen["rows"] == ([{"id": str(train)}], [{"id": str(bench)}])


@pytest.mark.parametrize("exc, expected", [
    (OSError("disk gone"), "OSError: disk gone"),
    (ValueError("bad row"), "ValueError: bad row"),
    (json.JSONDecodeError("Expecting value", "doc", 0),
     "JSONDecodeError: Expecting value: line 1 column 1 (char 0)"),
])
def test_contamination_reports_loader_errors(monkeypatch, tmp_path, exc, expected):
    def boom(_path):
        raise exc

    monkeypatch.setattr(M, "_load_jsonl", boom)
    assert M._contamination(tmp_path / "t.jsonl", tmp_path / "b.jsonl") == {
        "status": "error", "error": expected,
    }


def test_contamination_reports_audit_errors(monkeypatch, tmp_path):
    def boom(_train, _bench):
        raise ValueError("audit exploded")

    monkeypatch.setattr(M, "_load_jsonl", lambda path: [])
    monkeypatch.setattr(M, "audit_leakage", boom)
    assert M._contamination(tmp_path / "t.jsonl", tmp_path / "b.jsonl") == {
        "status": "error", "error": "ValueError: audit exploded",
    }


# --------------------------------------------------------------------------- #
# hermeticity guard
# --------------------------------------------------------------------------- #

def test_in_memory_helpers_ignore_process_state(monkeypatch):
    monkeypatch.setattr(sys, "version", "V")
    monkeypatch.setattr(platform, "platform", lambda: "P")
    monkeypatch.setenv("HF_TOKEN", "first")
    baseline_env = M._environment({})
    baseline_hash = M.hash_path("org/model:tag")

    monkeypatch.setenv("HF_TOKEN", "second")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    def forbidden(*args, **kwargs):
        raise AssertionError("pure helper spawned a subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    assert M._environment({}) == baseline_env
    assert M.hash_path("org/model:tag") == baseline_hash
    assert M._entries(["org/model:tag"])[0] == baseline_hash
