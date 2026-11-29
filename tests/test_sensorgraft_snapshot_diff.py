"""Offline coverage for the read-only two-snapshot hash diff tool."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import sensorgraft_snapshot_diff as diff_tool


def make_pair(tmp_path: Path) -> tuple[Path, Path]:
    old = tmp_path / "old"
    new = tmp_path / "new"
    for root in (old, new):
        (root / "sub").mkdir(parents=True)
    (old / "keep.txt").write_bytes(b"alpha")
    (new / "keep.txt").write_bytes(b"alpha")
    (old / "changed.txt").write_bytes(b"old-value")
    (new / "changed.txt").write_bytes(b"new-value")
    (old / "removed.txt").write_bytes(b"gone")
    (new / "added.txt").write_bytes(b"fresh")
    (old / "sub" / "nested.txt").write_bytes(b"nested-old")
    (new / "sub" / "nested.txt").write_bytes(b"nested-new")
    try:
        (old / "link.txt").symlink_to("keep.txt")
    except (OSError, NotImplementedError):  # pragma: no cover - platform guard
        pass
    return old, new


def test_diff_classifies_changed_added_removed_and_unchanged(tmp_path):
    old, new = make_pair(tmp_path)
    report = diff_tool.compare(old, new)
    assert report["has_differences"] is True
    assert report["unchanged"] == 1
    assert [r["path"] for r in report["changed"]] == ["changed.txt", "sub/nested.txt"]
    assert [r["path"] for r in report["added"]] == ["added.txt"]
    assert [r["path"] for r in report["removed"]] == ["removed.txt"]
    assert report["skipped_non_regular"]["old"] >= 1  # sub/ dir + symlink
    assert report["skipped_non_regular"]["new"] >= 1  # sub/ dir
    for row in report["changed"]:
        assert len(row["old_hash"]) == 64 and len(row["new_hash"]) == 64
        assert row["old_hash"] != row["new_hash"]
    assert report["added"][0]["hash"] == hashlib.sha256(b"fresh").hexdigest()
    assert report["removed"][0]["hash"] == hashlib.sha256(b"gone").hexdigest()


def test_identical_snapshots_have_no_differences(tmp_path):
    old, _ = make_pair(tmp_path)
    report = diff_tool.compare(old, old)
    assert report["has_differences"] is False
    assert report["unchanged"] == 4
    assert report["changed"] == report["added"] == report["removed"] == []


def test_symlink_target_is_not_followed(tmp_path):
    old, new = make_pair(tmp_path)
    # Point a symlink at a file that only exists in the new snapshot; if it
    # were followed, hashing would fail rather than skipping the entry.
    (old / "dangling").symlink_to("missing-target")
    report = diff_tool.compare(old, new)
    assert "dangling" not in {r["path"] for r in report["changed"]}


def test_cli_json_exit_codes_and_fail_on_diff(tmp_path):
    old, new = make_pair(tmp_path)
    assert diff_tool.main([str(old), str(new)]) == 0
    assert diff_tool.main([str(old), str(new), "--fail-on-diff"]) == 1
    assert diff_tool.main([str(old), str(old), "--fail-on-diff"]) == 0
    assert diff_tool.main([str(old), str(tmp_path / "absent")]) == 2


def test_alternate_algorithm_and_text_format(tmp_path, capsys):
    old, new = make_pair(tmp_path)
    code = diff_tool.main(
        [str(old), str(new), "--algorithm", "md5", "--format", "text"]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "hash: md5" in text
    assert "added.txt" in text and "removed.txt" in text


def test_snapshot_root_must_be_directory(tmp_path, capsys):
    file_root = tmp_path / "not-a-dir"
    file_root.write_bytes(b"x")
    with pytest.raises(diff_tool.SnapshotError):
        diff_tool.snapshot(file_root, "sha256")
