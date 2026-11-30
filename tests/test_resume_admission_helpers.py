"""Hermetic tests for the pure helpers in src.resume_admission.

No real checkpoint directories, partition manifests, restore auditors, GPU
work or environment variables are used. ``_isdir``/``_isfile`` are exercised
against in-memory path look-alikes, and ``evaluate`` is driven with scripted
existence helpers plus a fake manifest. Every gate can therefore be pinned
without touching the operator's staging tree.
"""
from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import stat
import sys

import pytest

from src import resume_admission as r

# Fixed, obviously-fake absolute paths. Nothing here is ever created on disk.
RUN = Path("/scripted/outputs/checkpoints/qwen3-8b-sft-r1")
CHECKPOINT = RUN / "checkpoint-150"
DATA = Path("/scripted/data/clean-train.jsonl")
PARTITION = {
    "train_path": str(DATA),
    "contamination": {"status": "clean", "overlap_count": 0},
}
BACKUP = {
    "restore_test_passed": True,
    "status": "VERIFIED_RESTORE",
    "may_release_source": False,
}
PREFLIGHT = {
    "restore_test_passed": True,
    "may_resume": True,
    "reasons": [],
    "checkpoint": {"step": 150},
}


class _Mode:
    """Minimal stand-in for the result of ``Path.lstat()``."""

    def __init__(self, mode: int):
        self.st_mode = mode


class _Size:
    """Minimal stand-in for the result of ``Path.stat()``."""

    def __init__(self, size: int):
        self.st_size = size


class _PathStub:
    """Path look-alike whose ``lstat`` result is scripted, never real."""

    def __init__(self, mode: int | None = None, error: OSError | None = None):
        self.mode = mode
        self.error = error
        self.lstat_calls = 0

    def lstat(self) -> _Mode:
        self.lstat_calls += 1
        if self.error is not None:
            raise self.error
        return _Mode(self.mode if self.mode is not None else 0)


class _SplitStub:
    """In-memory stand-in for the partition manifest ``Path``."""

    def __init__(self, payload=PARTITION, *, size: int | None = None,
                 text: str | None = None, read_error: Exception | None = None):
        self._text = text if text is not None else json.dumps(payload)
        self._size = len(self._text.encode("utf-8")) if size is None else size
        self._read_error = read_error
        self.read_calls = 0

    def stat(self) -> _Size:
        return _Size(self._size)

    def read_text(self, *args, **kwargs) -> str:
        self.read_calls += 1
        if self._read_error is not None:
            raise self._read_error
        return self._text


@pytest.fixture
def fake_fs(monkeypatch):
    """Replace both existence helpers with scripted, in-memory answers."""
    state = {"dirs": set(), "files": set(), "split_exists": True}

    def isdir(path):
        return not any(str(path) == denied for denied in state["dirs"])

    def isfile(path):
        if isinstance(path, _SplitStub):
            return state["split_exists"]
        return not any(str(path) == denied for denied in state["files"])

    monkeypatch.setattr(r, "_isdir", isdir)
    monkeypatch.setattr(r, "_isfile", isfile)
    return state


def inputs(*, split=None):
    """Return a fully scripted admissible request (deep enough to mutate)."""
    return {
        "requested": str(CHECKPOINT),
        "output_dir": str(RUN),
        "data_path": str(DATA),
        "model_name": str(r.EXPECTED_MODEL),
        "backup": copy.deepcopy(BACKUP),
        "preflight": copy.deepcopy(PREFLIGHT),
        "run_dir": RUN,
        "split": split if split is not None else _SplitStub(),
    }


# ---------------------------------------------------------------------------
# _isdir / _isfile -- lstat-based, never follows the link
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode,expected", [
    (stat.S_IFDIR | 0o755, True),
    (stat.S_IFREG | 0o644, False),
    (stat.S_IFLNK | 0o777, False),
    (stat.S_IFIFO | 0o644, False),
])
def test_isdir_reads_lstat_mode(mode, expected):
    stub = _PathStub(mode)
    assert r._isdir(stub) is expected
    assert stub.lstat_calls == 1


@pytest.mark.parametrize("mode,expected", [
    (stat.S_IFREG | 0o644, True),
    (stat.S_IFDIR | 0o755, False),
    (stat.S_IFLNK | 0o777, False),
    (stat.S_IFCHR | 0o644, False),
])
def test_isfile_reads_lstat_mode(mode, expected):
    stub = _PathStub(mode)
    assert r._isfile(stub) is expected
    assert stub.lstat_calls == 1


@pytest.mark.parametrize("error", [
    FileNotFoundError("missing"),
    PermissionError("denied"),
    OSError("io failure"),
])
def test_existence_helpers_fail_closed_on_oserror(error):
    assert r._isdir(_PathStub(stat.S_IFDIR, error)) is False
    assert r._isfile(_PathStub(stat.S_IFREG, error)) is False


def test_symlink_mode_is_never_treated_as_dir_or_file():
    """A symlink's lstat mode is a link, even if its target is a directory."""
    stub = _PathStub(stat.S_IFLNK)
    assert r._isdir(stub) is False
    assert r._isfile(stub) is False


# ---------------------------------------------------------------------------
# Decision -- frozen value object
# ---------------------------------------------------------------------------


def test_decision_is_a_frozen_value_object():
    decision = r.Decision(False, "denied_reason")
    assert decision.allowed is False
    assert decision.reason == "denied_reason"
    assert decision == r.Decision(False, "denied_reason")
    with pytest.raises(FrozenInstanceError):
        decision.allowed = True


# ---------------------------------------------------------------------------
# evaluate: request shape and path identity
# ---------------------------------------------------------------------------


def test_fully_scripted_receipt_is_allowed(fake_fs):
    assert r.evaluate(**inputs()) == r.Decision(True, "independently_verified_resume")


@pytest.mark.parametrize("requested", [
    None, 0, 150, b"/scripted/checkpoint-150", "", "relative/checkpoint-150",
    "checkpoint-150", "~/checkpoint-150",
])
def test_non_absolute_request_denied(fake_fs, requested):
    kw = inputs()
    kw["requested"] = requested
    assert r.evaluate(**kw).reason == "explicit_absolute_checkpoint_required"


@pytest.mark.parametrize("name", [
    "checkpoint-0", "checkpoint-01", "checkpoint", "checkpoint-", "checkpoint-1x",
    "ckpt-150", "checkpoint-150-backup", "checkpoint--1", "checkpoint-1.5",
])
def test_invalid_numeric_checkpoint_names_denied(fake_fs, name):
    kw = inputs()
    kw["requested"] = str(RUN / name)
    assert r.evaluate(**kw).reason == "invalid_numeric_checkpoint"


def test_checkpoint_parent_must_equal_run_dir(fake_fs):
    kw = inputs()
    kw["requested"] = str(RUN / "nested" / "checkpoint-150")
    assert r.evaluate(**kw).reason == "checkpoint_output_mismatch"


def test_path_traversal_denied(fake_fs):
    kw = inputs()
    kw["requested"] = str(RUN / ".." / RUN.name / "checkpoint-150")
    assert r.evaluate(**kw).reason == "checkpoint_output_mismatch"


@pytest.mark.parametrize("output_dir", ["/scripted/other", "", str(RUN / "child")])
def test_output_dir_must_equal_run_dir(fake_fs, output_dir):
    kw = inputs()
    kw["output_dir"] = output_dir
    assert r.evaluate(**kw).reason == "checkpoint_output_mismatch"


@pytest.mark.parametrize("missing", ["run", "checkpoint"])
def test_missing_or_symlinked_checkpoint_denied(fake_fs, missing):
    kw = inputs()
    fake_fs["dirs"].add(str(RUN if missing == "run" else CHECKPOINT))
    assert r.evaluate(**kw).reason == "checkpoint_unavailable_or_symlinked"


@pytest.mark.parametrize("model_name", [
    "/dev/null", str(r.EXPECTED_MODEL) + "-suffix", "Qwen3-8B", "models/Qwen3-8B",
])
def test_base_model_must_match_exact_path(fake_fs, model_name):
    kw = inputs()
    kw["model_name"] = model_name
    assert r.evaluate(**kw).reason == "base_model_mismatch"


# ---------------------------------------------------------------------------
# evaluate: split manifest and training data identity
# ---------------------------------------------------------------------------


def test_absent_split_denied(fake_fs):
    fake_fs["split_exists"] = False
    assert r.evaluate(**inputs()).reason == "split_manifest_absent"


@pytest.mark.parametrize("size,allowed", [
    (2 * 1024 * 1024 - 1, True),
    (2 * 1024 * 1024, True),
    (2 * 1024 * 1024 + 1, False),
])
def test_split_size_limit_is_inclusive(fake_fs, size, allowed):
    split = _SplitStub(size=size)
    decision = r.evaluate(**inputs(split=split))
    assert decision.allowed is allowed
    if not allowed:
        assert decision.reason == "split_manifest_invalid"
        assert split.read_calls == 0  # oversized input is rejected before parsing


@pytest.mark.parametrize("text", [
    "{not json",
    "",
    "[]",
    "null",
    '"a string"',
    json.dumps({"train_path": str(DATA)}),
    json.dumps({"contamination": PARTITION["contamination"]}),
])
def test_malformed_manifest_denies(fake_fs, text):
    decision = r.evaluate(**inputs(split=_SplitStub(text=text)))
    assert decision.reason == "split_manifest_invalid"


@pytest.mark.parametrize("error", [
    OSError("io failure"),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
])
def test_unreadable_manifest_denies(fake_fs, error):
    decision = r.evaluate(**inputs(split=_SplitStub(read_error=error)))
    assert decision.reason == "split_manifest_invalid"


@pytest.mark.parametrize("source", ["/scripted/data/other.jsonl", 150, None, ["x"]])
def test_manifest_source_must_match_data_path_exactly(fake_fs, source):
    payload = {"train_path": source, "contamination": PARTITION["contamination"]}
    decision = r.evaluate(**inputs(split=_SplitStub(payload)))
    assert decision.reason == "exact_training_split_mismatch"


def test_manifest_source_file_must_exist(fake_fs):
    fake_fs["files"].add(str(DATA))
    assert r.evaluate(**inputs()).reason == "exact_training_split_mismatch"


@pytest.mark.parametrize("contamination", [
    None,
    "clean",
    [],
    {"status": "dirty", "overlap_count": 0},
    {"status": "clean", "overlap_count": 1},
    {"status": "clean", "overlap_count": "0"},
    {"status": "clean", "overlap_count": True},
    {"status": "clean"},
])
def test_contamination_gate(fake_fs, contamination):
    payload = {"train_path": str(DATA), "contamination": contamination}
    decision = r.evaluate(**inputs(split=_SplitStub(payload)))
    assert decision.reason == "training_split_contaminated"


# ---------------------------------------------------------------------------
# evaluate: independent audit receipts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["backup", "preflight"])
@pytest.mark.parametrize("value", [None, [], "verified", 0, True])
def test_nondict_audits_denied(fake_fs, field, value):
    kw = inputs()
    kw[field] = value
    assert r.evaluate(**kw).reason == "independent_audits_missing"


@pytest.mark.parametrize("backup", [
    {},
    {"restore_test_passed": 1, "status": "VERIFIED_RESTORE", "may_release_source": False},
    {"restore_test_passed": True, "status": "verified_restore", "may_release_source": False},
    {"restore_test_passed": True, "status": "VERIFIED_RESTORE", "may_release_source": 0},
    {"restore_test_passed": True, "status": "VERIFIED_RESTORE", "may_release_source": True},
    {"restore_test_passed": True, "status": "VERIFIED_RESTORE"},
])
def test_restore_custody_fields_denied(fake_fs, backup):
    kw = inputs()
    kw["backup"] = backup
    assert r.evaluate(**kw).reason == "restore_custody_not_verified"


@pytest.mark.parametrize("preflight", [
    {"restore_test_passed": 1, "may_resume": True, "reasons": [], "checkpoint": {"step": 150}},
    {"restore_test_passed": True, "may_resume": 1, "reasons": [], "checkpoint": {"step": 150}},
    {"restore_test_passed": True, "may_resume": True, "reasons": ["gpu"], "checkpoint": {"step": 150}},
    {"restore_test_passed": True, "may_resume": True, "reasons": (), "checkpoint": {"step": 150}},
    {"restore_test_passed": True, "may_resume": True, "reasons": None, "checkpoint": {"step": 150}},
])
def test_resume_dependency_fields_denied(fake_fs, preflight):
    kw = inputs()
    kw["preflight"] = preflight
    assert r.evaluate(**kw).reason == "resume_dependency_not_verified"


@pytest.mark.parametrize("checkpoint", [
    None, "checkpoint-150", [], 150, {}, {"step": 149}, {"step": "150"}, {"step": None},
])
def test_verified_checkpoint_step_must_match_path(fake_fs, checkpoint):
    kw = inputs()
    kw["preflight"] = dict(PREFLIGHT, checkpoint=checkpoint)
    assert r.evaluate(**kw).reason == "verified_checkpoint_step_mismatch"


def test_preflight_without_checkpoint_receipt_denied(fake_fs):
    kw = inputs()
    kw["preflight"] = {"restore_test_passed": True, "may_resume": True, "reasons": []}
    assert r.evaluate(**kw).reason == "verified_checkpoint_step_mismatch"


def test_verified_step_follows_requested_checkpoint_name(fake_fs):
    kw = inputs()
    kw["requested"] = str(RUN / "checkpoint-151")
    assert r.evaluate(**kw).reason == "verified_checkpoint_step_mismatch"


def test_extra_receipt_keys_are_harmless(fake_fs):
    kw = inputs()
    kw["backup"]["operator_note"] = "synthetic"
    kw["preflight"]["extra"] = {"anything": True}
    assert r.evaluate(**kw).allowed is True


def test_first_failing_gate_wins(fake_fs):
    kw = inputs()
    kw["requested"] = "relative/checkpoint-150"
    kw["backup"] = {}
    assert r.evaluate(**kw).reason == "explicit_absolute_checkpoint_required"


# ---------------------------------------------------------------------------
# check_live -- fail closed when the live auditors cannot even be loaded
# ---------------------------------------------------------------------------


def test_check_live_fails_closed_without_auditors(monkeypatch):
    monkeypatch.setitem(sys.modules, "scripts.resume_backup_audit", None)
    monkeypatch.setitem(sys.modules, "scripts.qwen_resume_preflight", None)
    decision = r.check_live(str(CHECKPOINT), output_dir=str(RUN),
                            data_path=str(DATA), model_name=str(r.EXPECTED_MODEL))
    assert decision == r.Decision(False, "independent_audits_unavailable")
