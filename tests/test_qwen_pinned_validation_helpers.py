"""Hermetic unit tests for the Qwen custody copy's pin-validation helpers.

The helpers under test verify an externally pinned NFS backup mount and copy
an externally pinned manifest's exact bytes into a private stage. Nothing here
touches a production mount, manifest, GPU or service: the mount table is a
synthetic string and every manifest lives under ``tmp_path``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import qwen_atomic_custody_copy as c
from scripts import qwen_restored_file_integrity as integrity


# ── pinned NFS mount validation ─────────────────────────────────────────────


@pytest.fixture
def pinned_mount(monkeypatch, tmp_path):
    """Substitute synthetic values for every production mount constant."""
    destination = tmp_path / "pinned-backup"
    monkeypatch.setattr(c, "DESTINATION", destination)
    monkeypatch.setattr(c, "EXPECTED_MOUNT", "/synthetic/backup-export")
    monkeypatch.setattr(c, "EXPECTED_NFS_SOURCE", "10.0.0.7:/synthetic/export")
    return destination


def _fake_mountinfo(monkeypatch, text):
    """Feed a synthetic /proc/self/mountinfo to Path.read_text only."""
    original = Path.read_text

    def read(self, *args, **kwargs):
        if str(self) == "/proc/self/mountinfo":
            if text is None:
                raise OSError("synthetic unreadable mount table")
            return text
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)


def _mount_line(*, mount=None, options="rw,relatime", fstype="nfs4", source=None):
    mount = c.EXPECTED_MOUNT if mount is None else mount
    source = c.EXPECTED_NFS_SOURCE if source is None else source
    return f"42 1 0:9 / {mount} {options} - {fstype} {source} vers=4.2\n"


def test_pinned_mount_accepts_exact_read_write_nfs4_entry(monkeypatch, pinned_mount):
    _fake_mountinfo(
        monkeypatch,
        "not a mount entry\n" + _mount_line() + "43 1 0:10 /other /tmp rw - tmpfs tmpfs\n",
    )
    assert c._expected_independent_nfs_mount(pinned_mount) is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"options": "ro,relatime"},
        {"fstype": "nfs3"},
        {"source": "10.0.0.8:/synthetic/other-export"},
        {"mount": "/synthetic/not-the-pinned-mount"},
    ],
    ids=["read-only", "wrong-fs-type", "wrong-source", "wrong-mountpoint"],
)
def test_pinned_mount_rejects_drifted_entries(monkeypatch, pinned_mount, kwargs):
    _fake_mountinfo(monkeypatch, _mount_line(**kwargs))
    assert c._expected_independent_nfs_mount(pinned_mount) is False


def test_pinned_mount_rejects_malformed_entry_without_separator(
    monkeypatch, pinned_mount
):
    line = (
        "42 1 0:9 / /synthetic/backup-export rw,relatime "
        "nfs4 10.0.0.7:/synthetic/export\n"
    )
    _fake_mountinfo(monkeypatch, line)
    assert c._expected_independent_nfs_mount(pinned_mount) is False


def test_pinned_mount_rejects_noncanonical_destination_without_reading_mount_table(
    monkeypatch, pinned_mount
):
    def forbidden_read(self, *args, **kwargs):
        raise AssertionError("mount table must not be consulted for another destination")

    monkeypatch.setattr(Path, "read_text", forbidden_read)
    assert c._expected_independent_nfs_mount(pinned_mount.parent) is False


def test_pinned_mount_fails_closed_when_mount_table_unreadable(
    monkeypatch, pinned_mount
):
    _fake_mountinfo(monkeypatch, None)
    assert c._expected_independent_nfs_mount(pinned_mount) is False


# ── pinned manifest byte copying ────────────────────────────────────────────


def _trusted_manifest(tmp_path, doc=None):
    doc = {"policy": "pinned", "checkpoint_steps": [100, 150]} if doc is None else doc
    payload = json.dumps(doc).encode()
    path = tmp_path / "trusted-manifest.json"
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest(), doc


def test_pinned_manifest_stages_exact_approved_bytes(tmp_path):
    trusted, sha, doc = _trusted_manifest(tmp_path)
    stage = tmp_path / "staged-manifest.json"

    c._write_pinned_manifest(trusted, stage, sha, doc)

    assert stage.read_bytes() == trusted.read_bytes()
    assert hashlib.sha256(stage.read_bytes()).hexdigest() == sha
    assert stage.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "mutate,reason",
    [
        (
            lambda trusted: trusted.write_bytes(b'{"policy": "pinned", "changed": true}'),
            "trusted_manifest_changed_during_copy",
        ),
        (
            lambda trusted: trusted.write_text(json.dumps(json.loads(trusted.read_text()), indent=2)),
            "trusted_manifest_changed_during_copy",
        ),
    ],
    ids=["different-bytes", "reformatted-same-doc"],
)
def test_pinned_manifest_rejects_changed_trusted_bytes(tmp_path, mutate, reason):
    trusted, sha, doc = _trusted_manifest(tmp_path)
    mutate(trusted)
    stage = tmp_path / "staged-manifest.json"

    with pytest.raises(c.CustodyHold, match=reason):
        c._write_pinned_manifest(trusted, stage, sha, doc)
    assert not stage.exists()


def test_pinned_manifest_rejects_invalid_json_even_with_matching_digest(tmp_path):
    trusted, _, doc = _trusted_manifest(tmp_path)
    payload = b"{not json"
    trusted.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    stage = tmp_path / "staged-manifest.json"

    with pytest.raises(c.CustodyHold, match="trusted_manifest_invalid_before_staging"):
        c._write_pinned_manifest(trusted, stage, sha, doc)
    assert not stage.exists()


def test_pinned_manifest_rejects_oversized_trusted_bytes(tmp_path):
    trusted, _, _ = _trusted_manifest(tmp_path)
    payload = json.dumps({"blob": "a" * integrity.MAX_MANIFEST_BYTES}).encode()
    trusted.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    stage = tmp_path / "staged-manifest.json"

    with pytest.raises(c.CustodyHold, match="trusted_manifest_changed_during_copy"):
        c._write_pinned_manifest(trusted, stage, sha, json.loads(payload))
    assert not stage.exists()


def test_pinned_manifest_rejects_symbolic_trusted_path(tmp_path):
    trusted, sha, doc = _trusted_manifest(tmp_path)
    alias = tmp_path / "alias-manifest.json"
    alias.symlink_to(trusted)
    stage = tmp_path / "staged-manifest.json"

    with pytest.raises(c.CustodyHold, match="trusted_manifest_replaced_before_staging"):
        c._write_pinned_manifest(alias, stage, sha, doc)
    assert not stage.exists()


def test_pinned_manifest_rejects_unreadable_trusted_file(tmp_path, monkeypatch):
    trusted, sha, doc = _trusted_manifest(tmp_path)
    original = Path.read_bytes

    def read(self, *args, **kwargs):
        if self == trusted:
            raise OSError("synthetic read failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", read)
    stage = tmp_path / "staged-manifest.json"

    with pytest.raises(c.CustodyHold, match="trusted_manifest_unavailable_before_staging"):
        c._write_pinned_manifest(trusted, stage, sha, doc)
    assert not stage.exists()


def test_pinned_manifest_does_not_replace_an_existing_stage(tmp_path):
    trusted, sha, doc = _trusted_manifest(tmp_path)
    stage = tmp_path / "staged-manifest.json"
    stage.write_text("another writer's stage")

    with pytest.raises(FileExistsError):
        c._write_pinned_manifest(trusted, stage, sha, doc)
    assert stage.read_text() == "another writer's stage"


def test_pinned_manifest_rechecks_the_written_stage_digest(tmp_path, monkeypatch):
    trusted, sha, doc = _trusted_manifest(tmp_path)
    stage = tmp_path / "staged-manifest.json"
    monkeypatch.setattr(c, "_hash_bytes", lambda _: "0" * 64)

    with pytest.raises(c.CustodyHold, match="staged_manifest_digest_mismatch"):
        c._write_pinned_manifest(trusted, stage, sha, doc)
