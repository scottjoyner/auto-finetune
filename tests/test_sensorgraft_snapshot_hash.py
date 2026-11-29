"""Offline determinism and filter coverage for the snapshot SHA256 manifest tool."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from scripts import sensorgraft_snapshot_hash as hash_tool


def make_root(tmp_path: Path) -> Path:
    """Build a repeatable tree with two snapshots, nested files and a symlink."""
    root = tmp_path / "ci"
    for name in ("sensorgraft-a", "sensorgraft-b"):
        snap = root / name
        (snap / "sub").mkdir(parents=True)
        (snap / "alpha.txt").write_bytes(b"alpha")
        (snap / "sub" / "nested.txt").write_bytes(b"nested")
    (root / "sensorgraft-a" / "beta.bin").write_bytes(bytes(range(256)))
    (root / "sensorgraft-b" / "beta.bin").write_bytes(bytes(range(255, -1, -1)))
    (root / "unrelated").mkdir()
    (root / "unrelated" / "ignore.txt").write_bytes(b"ignore")
    try:
        (root / "sensorgraft-a" / "link.txt").symlink_to("alpha.txt")
    except (OSError, NotImplementedError):  # pragma: no cover - platform guard
        pass
    return root


def without_timestamp(manifest: dict) -> dict:
    """Drop the only intentionally volatile field before comparing manifests."""
    return {key: value for key, value in manifest.items() if key != "generated_at_utc"}


def run_main(monkeypatch, capsys, *args) -> tuple[int, object]:
    """Invoke the CLI main() with an explicit argv and capture both streams."""
    monkeypatch.setattr(sys, "argv", ["sensorgraft_snapshot_hash.py", *map(str, args)])
    code = hash_tool.main()
    return code, capsys.readouterr()


def test_manifest_shape_aggregates_and_sorted_rows(tmp_path):
    root = make_root(tmp_path)
    manifest = hash_tool.build_manifest(root)

    assert manifest["schema_version"] == 1
    assert manifest["kind"] == "sensorgraft_snapshot_hash_manifest"
    assert manifest["read_only"] is True
    assert manifest["complete"] is True
    assert manifest["root"] == str(root)
    assert manifest["pattern"] == hash_tool.DEFAULT_PATTERN
    assert manifest["errors"] == []
    assert manifest["snapshot_count"] == 2
    assert manifest["file_count"] == 6
    assert manifest["total_bytes"] == 2 * (5 + 256 + 6)

    names = [entry["name"] for entry in manifest["snapshots"]]
    assert names == ["sensorgraft-a", "sensorgraft-b"]
    for entry in manifest["snapshots"]:
        assert [row["path"] for row in entry["files"]] == [
            "alpha.txt", "beta.bin", "sub/nested.txt"
        ]
        assert entry["file_count"] == 3
        assert entry["total_bytes"] == sum(row["bytes"] for row in entry["files"])
        assert entry["sha256"] == hash_tool.rows_digest(entry["files"])
        for row in entry["files"]:
            assert len(row["sha256"]) == 64
    assert manifest["snapshots"][0]["files"][0]["sha256"] == hashlib.sha256(b"alpha").hexdigest()


def test_manifest_is_deterministic_across_rebuilds_and_mtime_changes(tmp_path):
    root = make_root(tmp_path)
    first = without_timestamp(hash_tool.build_manifest(root))

    # mtime is deliberately not part of the hash: touching a file without
    # changing its bytes must leave the manifest byte-for-byte identical.
    os.utime(root / "sensorgraft-a" / "alpha.txt", (1, 1))
    second = without_timestamp(hash_tool.build_manifest(root))

    assert first == second
    assert json.dumps(first, indent=2, sort_keys=True) == json.dumps(
        second, indent=2, sort_keys=True
    )
    # Serialisation is stable regardless of the dict's insertion order.
    shuffled = dict(reversed(list(first.items())))
    assert json.dumps(first, sort_keys=True) == json.dumps(shuffled, sort_keys=True)


def test_rows_digest_is_content_keyed_and_order_stable():
    rows = [
        {"path": "a.txt", "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()},
        {"path": "b.txt", "bytes": 3, "sha256": hashlib.sha256(b"xyz").hexdigest()},
    ]
    digest = hash_tool.rows_digest(rows)
    assert len(digest) == 64
    reordered_keys = [dict(reversed(list(row.items()))) for row in rows]
    assert hash_tool.rows_digest(reordered_keys) == digest

    changed = [dict(rows[0], sha256=hashlib.sha256(b"abd").hexdigest()), rows[1]]
    assert hash_tool.rows_digest(changed) != digest
    assert hash_tool.rows_digest([]) == hashlib.sha256(b"").hexdigest()


def test_snapshot_filter_selects_only_named_directories(tmp_path):
    root = make_root(tmp_path)

    manifest = hash_tool.build_manifest(root, snapshots=["sensorgraft-b"])
    assert manifest["snapshot_count"] == 1
    assert [entry["name"] for entry in manifest["snapshots"]] == ["sensorgraft-b"]
    assert manifest["file_count"] == 3

    # Repeating a name cannot duplicate an entry, and unknown names select nothing.
    repeated = hash_tool.build_manifest(root, snapshots=["sensorgraft-a", "sensorgraft-a"])
    assert repeated["snapshot_count"] == 1
    empty = hash_tool.build_manifest(root, snapshots=["absent"])
    assert empty["snapshot_count"] == 0
    assert empty["snapshots"] == []
    assert empty["file_count"] == 0
    assert empty["complete"] is True


def test_pattern_filter_and_symlinked_snapshot_exclusion(tmp_path):
    root = make_root(tmp_path)
    try:
        (root / "sensorgraft-link").symlink_to(
            root / "sensorgraft-a", target_is_directory=True
        )
    except (OSError, NotImplementedError):  # pragma: no cover - platform guard
        pass

    one = hash_tool.build_manifest(root, pattern="sensorgraft-a")
    assert [entry["name"] for entry in one["snapshots"]] == ["sensorgraft-a"]

    none = hash_tool.build_manifest(root, pattern="nothing-*")
    assert none["snapshot_count"] == 0

    all_snapshots = hash_tool.build_manifest(root)
    assert [entry["name"] for entry in all_snapshots["snapshots"]] == [
        "sensorgraft-a", "sensorgraft-b"
    ]


def test_skip_filter_omits_only_the_selected_paths(tmp_path):
    root = make_root(tmp_path)
    skipped = root / "sensorgraft-a" / "beta.bin"

    manifest = hash_tool.build_manifest(root, skip={skipped})
    first, second = manifest["snapshots"]
    assert [row["path"] for row in first["files"]] == ["alpha.txt", "sub/nested.txt"]
    assert first["file_count"] == 2
    assert first["total_bytes"] == len(b"alpha") + len(b"nested")
    assert manifest["file_count"] == 5
    assert "beta.bin" not in {row["path"] for row in first["files"]}
    # The identically named file in the other snapshot is not skipped.
    assert "beta.bin" in {row["path"] for row in second["files"]}


def test_symlinks_and_non_regular_entries_are_never_hashed(tmp_path):
    root = make_root(tmp_path)
    snap = root / "sensorgraft-a"

    assert hash_tool.regular_file(snap / "alpha.txt") is True
    assert hash_tool.regular_file(snap) is False
    assert hash_tool.regular_file(root / "missing") is False
    if (snap / "link.txt").is_symlink():
        assert hash_tool.regular_file(snap / "link.txt") is False

    manifest = hash_tool.build_manifest(root)
    assert "link.txt" not in {row["path"] for row in manifest["snapshots"][0]["files"]}


def test_unreadable_file_marks_manifest_incomplete(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    target = root / "sensorgraft-a" / "beta.bin"
    original = hash_tool.sha256_file

    def deny(path):
        if path == target:
            raise PermissionError("denied")
        return original(path)

    monkeypatch.setattr(hash_tool, "sha256_file", deny)
    manifest = hash_tool.build_manifest(root)

    assert manifest["complete"] is False
    assert manifest["errors"] == [
        {"snapshot": "sensorgraft-a", "path": "beta.bin", "error": "PermissionError"}
    ]
    assert [row["path"] for row in manifest["snapshots"][0]["files"]] == [
        "alpha.txt", "sub/nested.txt"
    ]


def test_write_manifest_is_sorted_atomic_and_matches_stdout(tmp_path, capsys):
    manifest = hash_tool.build_manifest(make_root(tmp_path))
    out = tmp_path / "reports" / "manifest.json"

    hash_tool.write_manifest(manifest, out)
    text = out.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert json.loads(text) == manifest
    assert list(json.loads(text)) == sorted(json.loads(text))
    assert list(tmp_path.rglob(".manifest.json.tmp-*")) == []

    hash_tool.write_manifest(manifest, None)
    assert capsys.readouterr().out == text


def test_cli_filters_output_and_exit_codes(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path)

    code, captured = run_main(
        monkeypatch, capsys, "--root", root, "--out", tmp_path / "full.json"
    )
    assert code == 0
    assert captured.out == ""
    assert "2 snapshots" in captured.err
    assert json.loads((tmp_path / "full.json").read_text())["snapshot_count"] == 2

    code, captured = run_main(
        monkeypatch, capsys, "--root", root, "--snapshot", "sensorgraft-b",
        "--out", tmp_path / "filtered.json",
    )
    assert code == 0
    filtered = json.loads((tmp_path / "filtered.json").read_text())
    assert [entry["name"] for entry in filtered["snapshots"]] == ["sensorgraft-b"]

    code, captured = run_main(monkeypatch, capsys, "--root", root, "--pattern", "sensorgraft-a")
    assert code == 0
    printed = json.loads(captured.out)
    assert [entry["name"] for entry in printed["snapshots"]] == ["sensorgraft-a"]

    target = root / "sensorgraft-a" / "alpha.txt"
    original = hash_tool.sha256_file

    def deny(path):
        if path == target:
            raise OSError("denied")
        return original(path)

    monkeypatch.setattr(hash_tool, "sha256_file", deny)
    code, _ = run_main(monkeypatch, capsys, "--root", root)
    assert code == 74


def test_cli_excludes_its_own_out_file_from_the_manifest(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path)
    out = root / "sensorgraft-a" / "manifest.json"

    for _ in range(2):
        code, _ = run_main(monkeypatch, capsys, "--root", root, "--out", out)
        assert code == 0

    manifest = json.loads(out.read_text())
    paths = {row["path"] for row in manifest["snapshots"][0]["files"]}
    assert "manifest.json" not in paths
    assert manifest["snapshot_count"] == 2
    assert manifest["file_count"] == 6
