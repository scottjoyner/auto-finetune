"""Hermetic tests for src.locking helpers.

No test here takes a kernel ``flock`` or opens a lock file: only the pure
request-mapping/merging helpers and the file-based diagnostic helpers are
exercised (owner records, atomic JSON writes, /proc readers).  All paths live
under pytest's ``tmp_path`` and every process/boot identifier is monkeypatched,
so the suite is safe to run in parallel worktrees while real training holds
leases on the shared lock directory.
"""
from __future__ import annotations

import json
import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from conftest import make_cfg
from src import locking as L

# ---------------------------------------------------------------------------
# helpers / stand-ins
# ---------------------------------------------------------------------------

HARVEST_CMDS = ["extract", "hermes", "clean", "analyze", "mine-repairs",
                "dedup", "profile"]
DATASET_WRITER_CMDS = ["format", "combine", "strata", "auto-balance",
                       "eval-split", "pretokenize", "binarize",
                       "dataset-version-restore"]
MODEL_CMDS = ["eval", "eval-all", "best", "sanity", "merge", "quantize",
              "report", "probe", "compare", "bench", "bench-compare",
              "bench-matrix"]


def _write_owner(base: Path, resource: str, name: str, data: dict) -> Path:
    """Write an owner JSON record under base/resource and return its path."""
    path = base / resource / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class _TextPath:
    """read_text()-only Path stand-in backed by a dict of pseudo-files."""

    def __init__(self, texts: dict[str, str]):
        self.texts = texts

    def __call__(self, value: str | Path):
        text = self.texts.get(str(value))
        if text is None:
            raise OSError(f"no such pseudo-file: {value}")
        return _Readable(text)


class _Readable:
    def __init__(self, text: str):
        self.text = text

    def read_text(self) -> str:
        return self.text


# ---------------------------------------------------------------------------
# ResourceRequest / ResourceBusy
# ---------------------------------------------------------------------------


def test_resource_request_is_frozen_and_defaults_to_exclusive():
    req = L.ResourceRequest("gpu")
    assert req.name == "gpu"
    assert req.shared is False
    with pytest.raises(FrozenInstanceError):
        req.shared = True  # type: ignore[misc]


def test_resource_busy_is_a_runtime_error():
    assert issubclass(L.ResourceBusy, RuntimeError)
    assert str(L.ResourceBusy("resource busy: gpu")) == "resource busy: gpu"


# ---------------------------------------------------------------------------
# _safe_name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value, expected", [
    ("hermes-reasoning", "hermes-reasoning"),
    ("", ""),
    ("a/b c.d:e@f", "a-b-c-d-e-f"),
    ("  padded  ", "--padded--"),
    ("Under_score-1", "Under_score-1"),
    ("训练_1", "训练_1"),  # str.isalnum() keeps non-ASCII letters
    ("emoji😀x", "emoji-x"),
])
def test_safe_name_sanitizes_checkpoint_labels(value, expected):
    assert L._safe_name(value) == expected


# ---------------------------------------------------------------------------
# command_resources
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", HARVEST_CMDS)
def test_harvest_commands_take_exclusive_harvest_lease(cmd):
    assert [(r.name, r.shared) for r in L.command_resources(cmd)] == [
        ("harvest", False)]


@pytest.mark.parametrize("cmd", DATASET_WRITER_CMDS)
def test_dataset_writer_commands_take_exclusive_dataset_lease(cmd):
    assert [(r.name, r.shared) for r in L.command_resources(cmd)] == [
        ("datasets", False)]


def test_mix_reads_datasets_shared():
    assert [(r.name, r.shared) for r in L.command_resources("mix")] == [
        ("datasets", True)]


def test_all_requires_both_exclusive_leases():
    assert [(r.name, r.shared) for r in L.command_resources("all")] == [
        ("harvest", False), ("datasets", False)]


@pytest.mark.parametrize("cmd", ["train", "dpo"])
@pytest.mark.parametrize("label", ["hermes-reasoning", "my/run label", None, ""])
def test_training_commands_take_shared_dataset_exclusive_gpu_and_checkpoint(cmd, label):
    reqs = [(r.name, r.shared) for r in L.command_resources(cmd, label)]
    safe = L._safe_name(label or "default")
    assert reqs == [("datasets", True), ("gpu", False),
                    (f"checkpoint-{safe}", False)]


def test_training_default_label_is_default():
    assert [r.name for r in L.command_resources("train")] == [
        "datasets", "gpu", "checkpoint-default"]


@pytest.mark.parametrize("device", ["cpu", "CPU", "CpU"])
def test_cpu_merge_avoids_gpu_lease(monkeypatch, device):
    monkeypatch.setenv("MERGE_DEVICE", device)
    assert [(r.name, r.shared) for r in L.command_resources("merge")] == [
        ("datasets", True)]


@pytest.mark.parametrize("device", ["", "cuda", "cpu:0", " cpu "])
def test_non_cpu_merge_still_requires_gpu(monkeypatch, device):
    monkeypatch.setenv("MERGE_DEVICE", device)
    assert [(r.name, r.shared) for r in L.command_resources("merge")] == [
        ("datasets", True), ("gpu", False)]


@pytest.mark.parametrize("cmd", MODEL_CMDS)
def test_model_commands_require_exclusive_gpu_for_local_runners(cmd):
    assert [(r.name, r.shared) for r in L.command_resources(cmd)] == [
        ("datasets", True), ("gpu", False)]


@pytest.mark.parametrize("cmd", MODEL_CMDS)
@pytest.mark.parametrize("runner", ["api", "lfm25", "minicpm5"])
def test_gpu_free_runners_skip_gpu_lease(cmd, runner):
    assert [(r.name, r.shared) for r in L.command_resources(cmd, runner=runner)] == [
        ("datasets", True)]


@pytest.mark.parametrize("runner", ["API", "local", "cpu", ""])
def test_unknown_or_local_runner_is_not_gpu_free(runner):
    assert [(r.name, r.shared) for r in L.command_resources("bench", runner=runner)] == [
        ("datasets", True), ("gpu", False)]


@pytest.mark.parametrize("cmd", ["scheduler-run", "scheduler-loop"])
def test_scheduler_commands_take_pipeline_lease(cmd):
    assert [(r.name, r.shared) for r in L.command_resources(cmd)] == [
        ("pipeline", False)]


@pytest.mark.parametrize("cmd", ["deploy", "rollback"])
def test_deploy_commands_take_deploy_lease(cmd):
    assert [(r.name, r.shared) for r in L.command_resources(cmd)] == [
        ("deploy", False)]


@pytest.mark.parametrize("cmd", ["", "unknown", "help", "Train"])
def test_unrecognized_commands_require_no_lease(cmd):
    assert L.command_resources(cmd) == []


def test_command_resources_returns_fresh_mutable_lists():
    first = L.command_resources("all")
    first.clear()
    assert [(r.name, r.shared) for r in L.command_resources("all")] == [
        ("harvest", False), ("datasets", False)]


def test_command_resources_ignores_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert [(r.name, r.shared) for r in L.command_resources("format")] == [
        ("datasets", False)]


# ---------------------------------------------------------------------------
# Lease / LeaseSet construction (no acquire -> no flock)
# ---------------------------------------------------------------------------


def test_lease_constructor_is_side_effect_free(tmp_path):
    lock_dir = tmp_path / "locks"
    req = L.ResourceRequest("datasets", shared=True)
    lease = L.Lease(str(lock_dir), req)
    assert lease.lock_dir == lock_dir
    assert lease.request is req
    assert lease.command == ""
    assert len(lease.lease_id) == 32
    assert int(lease.lease_id, 16) >= 0
    assert lease.fd is None and lease.owner_path is None
    assert not lock_dir.exists()


def test_lease_ids_are_unique():
    ids = {L.Lease("/unused", L.ResourceRequest("gpu")).lease_id for _ in range(20)}
    assert len(ids) == 20


def test_lease_set_merges_duplicates_with_exclusive_winning(tmp_path):
    lock_dir = str(tmp_path / "locks")
    leases = L.LeaseSet(lock_dir, [
        L.ResourceRequest("datasets", shared=True),
        L.ResourceRequest("gpu"),
        L.ResourceRequest("datasets"),  # exclusive must dominate the shared request
        L.ResourceRequest("alpha", shared=True),
    ], command="src.cli train").leases
    assert [lease.request.name for lease in leases] == ["alpha", "datasets", "gpu"]
    assert [lease.request.shared for lease in leases] == [True, False, False]
    assert all(lease.command == "src.cli train" for lease in leases)
    assert all(lease.fd is None and lease.owner_path is None for lease in leases)
    assert not (tmp_path / "locks").exists()  # constructor never locks or mkdirs


def test_lease_set_keeps_duplicate_shared_requests_shared(tmp_path):
    leases = L.LeaseSet(str(tmp_path / "locks"), [
        L.ResourceRequest("datasets", shared=True),
        L.ResourceRequest("datasets", shared=True),
    ]).leases
    assert len(leases) == 1
    assert leases[0].request.shared is True


def test_lease_set_empty_requests_and_release_are_no_ops(tmp_path):
    lock_dir = str(tmp_path / "locks")
    empty = L.LeaseSet(lock_dir, [])
    assert empty.leases == []
    empty.release()

    leases = L.LeaseSet(lock_dir, [L.ResourceRequest("gpu")])
    leases.release()
    leases.release()  # idempotent even when nothing was ever acquired
    assert not (tmp_path / "locks").exists()


# ---------------------------------------------------------------------------
# lock_dir / command_leases
# ---------------------------------------------------------------------------


def test_lock_dir_returns_config_path(tmp_path):
    cfg = make_cfg(paths={"lock_dir": str(tmp_path / "locks")})
    assert L.lock_dir(cfg) == str(tmp_path / "locks")


def test_command_leases_builds_leases_without_touching_lock_dir(tmp_path):
    cfg = make_cfg(paths={"lock_dir": str(tmp_path / "locks")})
    lease_set = L.command_leases(cfg, "train", "run-1")
    assert [lease.request.name for lease in lease_set.leases] == [
        "checkpoint-run-1", "datasets", "gpu"]
    assert all(lease.command == "src.cli train" for lease in lease_set.leases)
    assert not (tmp_path / "locks").exists()


def test_command_leases_propagates_runner(tmp_path):
    cfg = make_cfg(paths={"lock_dir": str(tmp_path / "locks")})
    lease_set = L.command_leases(cfg, "bench", runner="api")
    assert [lease.request.name for lease in lease_set.leases] == ["datasets"]


# ---------------------------------------------------------------------------
# atomic_write_json / _atomic_json
# ---------------------------------------------------------------------------


def test_atomic_write_json_creates_parent_and_pretty_json(tmp_path):
    path = tmp_path / "nested" / "deeper" / "owner.json"
    L.atomic_write_json(path, {"resource": "gpu", "pid": 7})
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "resource": "gpu", "pid": 7}
    assert '\n  "resource"' in path.read_text(encoding="utf-8")
    assert path.parent.is_dir()


def test_atomic_write_json_accepts_str_and_replaces_existing_file(tmp_path):
    path = tmp_path / "owner.json"
    path.write_text("stale", encoding="utf-8")
    L.atomic_write_json(str(path), ["a", "b"])
    assert json.loads(path.read_text(encoding="utf-8")) == ["a", "b"]
    assert list(tmp_path.iterdir()) == [path]  # no leftover .tmp files


def test_atomic_json_cleans_temp_and_preserves_target_on_dump_failure(tmp_path, monkeypatch):
    path = tmp_path / "owner.json"
    path.write_text("previous", encoding="utf-8")

    def boom(*args, **kwargs):
        raise ValueError("serialization failed")

    monkeypatch.setattr(L.json, "dump", boom)
    with pytest.raises(ValueError, match="serialization failed"):
        L.atomic_write_json(path, {"bad": True})
    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_json_cleans_temp_when_replace_fails(tmp_path, monkeypatch):
    path = tmp_path / "owner.json"
    path.write_text("previous", encoding="utf-8")

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(L.os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        L.atomic_write_json(path, {"new": True})
    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_json_fsyncs_file_and_directory(tmp_path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(L.os, "fsync", lambda fd: calls.append(fd))
    L.atomic_write_json(tmp_path / "owner.json", {"resource": "gpu"})
    assert len(calls) == 2  # file contents, then the containing directory


# ---------------------------------------------------------------------------
# active_owner_records
# ---------------------------------------------------------------------------


def test_active_owner_records_reads_all_resources_in_path_order(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "_boot_id", lambda: "boot-A")
    base = tmp_path / "owners"
    _write_owner(base, "gpu", "01", {"resource": "gpu", "pid": 1})
    _write_owner(base, "datasets", "02", {"resource": "datasets", "pid": 2})
    (base / "gpu" / "bad.json").write_text("{not json", encoding="utf-8")

    records = L.active_owner_records(str(tmp_path))
    assert [rec["resource"] for rec in records] == ["datasets", "gpu"]
    assert records[0]["pid"] == 2
    assert records[0]["owner_file"] == str(base / "datasets" / "02.json")


def test_active_owner_records_filters_by_resource_without_creating_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "_boot_id", lambda: "boot-A")
    base = tmp_path / "owners"
    _write_owner(base, "gpu", "01", {"resource": "gpu"})
    _write_owner(base, "datasets", "01", {"resource": "datasets"})

    records = L.active_owner_records(str(tmp_path), "gpu")
    assert [rec["owner_file"] for rec in records] == [str(base / "gpu" / "01.json")]
    assert L.active_owner_records(str(tmp_path), "missing") == []
    assert not (base / "missing").exists()


def test_active_owner_records_skips_unreadable_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "_boot_id", lambda: "boot-A")
    base = tmp_path / "owners"
    _write_owner(base, "gpu", "01", {"resource": "gpu"})
    # read_text() on a directory raises OSError, which must be skipped.
    (base / "gpu" / "dir.json").mkdir(parents=True)

    assert [rec["resource"] for rec in L.active_owner_records(str(tmp_path))] == ["gpu"]


def test_active_owner_records_reaps_stale_boot_and_dead_pids(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "_boot_id", lambda: "boot-A")
    current = os.getpid()
    base = tmp_path / "owners"
    live = _write_owner(base, "gpu", "live", {"resource": "gpu", "boot_id": "boot-A",
                                             "pid": current})
    other_boot = _write_owner(base, "gpu", "other-boot",
                              {"resource": "gpu", "boot_id": "boot-B", "pid": current})
    dead = _write_owner(base, "gpu", "dead",
                        {"resource": "gpu", "boot_id": "boot-A", "pid": 999999})
    no_pid = _write_owner(base, "gpu", "no-pid",
                          {"resource": "gpu", "boot_id": "boot-A"})

    def fake_kill(pid, sig):
        if pid != current:
            raise ProcessLookupError(pid)

    monkeypatch.setattr(L.os, "kill", fake_kill)
    records = L.active_owner_records(str(tmp_path), reap_stale=True)
    assert [rec["resource"] for rec in records] == ["gpu"]
    assert records[0]["owner_file"] == str(live)
    assert live.exists()
    assert not other_boot.exists()
    assert not dead.exists()
    assert not no_pid.exists()


def test_active_owner_records_without_reap_keeps_stale_files(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "_boot_id", lambda: "boot-A")
    stale = _write_owner(tmp_path / "owners", "gpu", "old",
                         {"resource": "gpu", "boot_id": "boot-B", "pid": 999999})

    records = L.active_owner_records(str(tmp_path), reap_stale=False)
    assert [rec["resource"] for rec in records] == ["gpu"]
    assert stale.exists()


# ---------------------------------------------------------------------------
# unmanaged_training_processes / legacy_training_processes
# ---------------------------------------------------------------------------


def test_unmanaged_training_processes_filters_leased_pids(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "active_owner_records", lambda lock_dir: [
        {"pid": 1234, "resource": "gpu"},
        {"pid": None, "resource": "harvest"},
    ])
    trainers = [{"pid": 1234, "command": "src.cli train --label=a"},
                {"pid": 5678, "command": "src.cli train --label=b"}]
    assert L.unmanaged_training_processes(str(tmp_path), trainers=trainers) == [trainers[1]]


def test_unmanaged_training_processes_coerces_string_pids(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "active_owner_records", lambda lock_dir: [
        {"pid": "1234", "resource": "gpu"},
    ])
    trainers = [{"pid": "1234", "command": "train"}, {"pid": 5678, "command": "train"}]
    assert L.unmanaged_training_processes(str(tmp_path), trainers=trainers) == [trainers[1]]


def test_unmanaged_training_processes_with_no_owners_returns_all(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "active_owner_records", lambda lock_dir: [])
    trainers = [{"pid": 1, "command": "train"}, {"pid": 2, "command": "train"}]
    assert L.unmanaged_training_processes(str(tmp_path), trainers=trainers) == trainers


def test_unmanaged_training_processes_scans_legacy_trainers_when_omitted(tmp_path, monkeypatch):
    trainers = [{"pid": 42, "command": "src.cli train"}]
    monkeypatch.setattr(L, "legacy_training_processes", lambda: trainers)
    monkeypatch.setattr(L, "active_owner_records", lambda lock_dir: [])
    assert L.unmanaged_training_processes(str(tmp_path)) == trainers


def test_legacy_training_processes_reads_only_real_trainers_from_fake_proc(tmp_path,
                                                                          monkeypatch):
    proc = tmp_path / "proc"

    def fake_path(value):
        return proc if str(value) == "/proc" else Path(value)

    def add_cmdline(pid: str, raw: bytes):
        entry = proc / pid
        entry.mkdir(parents=True, exist_ok=True)
        (entry / "cmdline").write_bytes(raw)

    add_cmdline("100", b"python\0-m\0src.cli\0train\0--label\0x\0")
    add_cmdline("200", b"python\0-m\0src.cli\0eval\0")
    add_cmdline(str(os.getpid()), b"python\0-m\0src.cli\0train\0")  # self skipped
    add_cmdline("400", b"python\0-m\0src.cli\0train\0bad\xff\0")  # decode errors replaced
    (proc / "not-a-pid").mkdir()
    (proc / "not-a-pid" / "cmdline").write_bytes(b"src.cli\0train\0")
    (proc / "500").mkdir()  # missing cmdline -> skipped
    (proc / "600").mkdir()
    (proc / "600" / "cmdline").mkdir()  # unreadable cmdline -> skipped

    monkeypatch.setattr(L, "Path", fake_path)
    found = sorted(L.legacy_training_processes(), key=lambda rec: rec["pid"])
    assert found == [
        {"pid": 100, "command": "python -m src.cli train --label x"},
        {"pid": 400, "command": "python -m src.cli train bad\ufffd"},
    ]


# ---------------------------------------------------------------------------
# _boot_id / _process_start
# ---------------------------------------------------------------------------


def test_boot_id_strips_whitespace(monkeypatch):
    monkeypatch.setattr(L, "Path", _TextPath({
        "/proc/sys/kernel/random/boot_id": "  boot-xyz\n",
    }))
    assert L._boot_id() == "boot-xyz"


def test_boot_id_falls_back_when_proc_is_unavailable(monkeypatch):
    monkeypatch.setattr(L, "Path", _TextPath({}))
    assert L._boot_id() == "unknown"


def test_process_start_returns_field_21(monkeypatch):
    fields = [f"f{i}" for i in range(25)]
    monkeypatch.setattr(L, "Path", _TextPath({
        "/proc/123/stat": " ".join(fields),
    }))
    assert L._process_start(123) == "f21"


@pytest.mark.parametrize("stat", ["", "f0 f1 f2"])
def test_process_start_falls_back_on_short_stat(monkeypatch, stat):
    monkeypatch.setattr(L, "Path", _TextPath({"/proc/123/stat": stat}))
    assert L._process_start(123) == "unknown"


def test_process_start_falls_back_on_missing_process(monkeypatch):
    monkeypatch.setattr(L, "Path", _TextPath({}))
    assert L._process_start(999999) == "unknown"
