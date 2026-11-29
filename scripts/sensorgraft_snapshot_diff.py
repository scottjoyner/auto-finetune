#!/usr/bin/env python3
"""Read-only diff of two sensorgraft snapshot directories, keyed by file content hash.

Every regular file under a snapshot root is keyed by its POSIX-style path
relative to that root and hashed by streaming its bytes. The two snapshots are
compared by (path, hash): a path in both roots with different hashes is
*changed*, a path only in the new root is *added*, and a path only in the old
root is *removed*. Symlinks and special files are skipped (never followed) and
counted in the report. Nothing is written to either snapshot.

Usage:
    python scripts/sensorgraft_snapshot_diff.py OLD_DIR NEW_DIR

Exit codes: 0 = comparison completed, 1 = differences found with
--fail-on-diff, 2 = invalid input / unreadable snapshot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
import sys

ALGORITHMS = ("sha256", "sha1", "md5")
CHUNK_SIZE = 1024 * 1024


class SnapshotError(Exception):
    """A snapshot root could not be read or hashed safely."""


def hash_file(path: Path, algorithm: str) -> str:
    """Return the hex digest of a regular file, streamed in bounded chunks."""
    digest = hashlib.new(algorithm)
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
                digest.update(chunk)
    except OSError as exc:
        raise SnapshotError(f"cannot read {path}: {exc}") from exc
    return digest.hexdigest()


def snapshot(root: Path, algorithm: str) -> tuple[dict[str, str], int]:
    """Map relative POSIX path -> hash for all regular files under ``root``.

    Returns the mapping plus the number of non-regular entries skipped. Raises
    SnapshotError if the root is missing, is not a directory, or a file cannot
    be hashed. Symlinks are never followed.
    """
    try:
        mode = root.lstat().st_mode
    except OSError as exc:
        raise SnapshotError(f"snapshot root not found: {root}: {exc}") from exc
    if not stat.S_ISDIR(mode):
        raise SnapshotError(f"snapshot root is not a directory: {root}")

    hashes: dict[str, str] = {}
    skipped = 0
    try:
        entries = sorted(root.rglob("*"))
    except OSError as exc:
        raise SnapshotError(f"cannot walk snapshot root {root}: {exc}") from exc

    for entry in entries:
        try:
            info = entry.lstat()
        except OSError as exc:
            raise SnapshotError(f"cannot stat {entry}: {exc}") from exc
        if not stat.S_ISREG(info.st_mode):
            skipped += 1
            continue
        rel = entry.relative_to(root).as_posix()
        hashes[rel] = hash_file(entry, algorithm)
    return hashes, skipped


def diff(old: dict[str, str], new: dict[str, str]) -> dict:
    """Build the changed/added/removed report from two path->hash mappings."""
    changed = [
        {"path": path, "old_hash": old[path], "new_hash": new[path]}
        for path in sorted(old.keys() & new.keys())
        if old[path] != new[path]
    ]
    added = [
        {"path": path, "hash": new[path]}
        for path in sorted(new.keys() - old.keys())
    ]
    removed = [
        {"path": path, "hash": old[path]}
        for path in sorted(old.keys() - new.keys())
    ]
    return {"changed": changed, "added": added, "removed": removed}


def compare(old_dir: Path, new_dir: Path, algorithm: str = "sha256") -> dict:
    """Compare two snapshot roots and return a deterministic JSON-ready report."""
    if algorithm not in ALGORITHMS:
        raise SnapshotError(f"unsupported hash algorithm: {algorithm}")
    old_hashes, old_skipped = snapshot(old_dir, algorithm)
    new_hashes, new_skipped = snapshot(new_dir, algorithm)
    result = diff(old_hashes, new_hashes)
    result.update(
        {
            "old_dir": str(old_dir),
            "new_dir": str(new_dir),
            "hash_algorithm": algorithm,
            "unchanged": len(old_hashes.keys() & new_hashes.keys()) - len(result["changed"]),
            "skipped_non_regular": {"old": old_skipped, "new": new_skipped},
            "has_differences": bool(
                result["changed"] or result["added"] or result["removed"]
            ),
        }
    )
    return result


def format_text(report: dict) -> str:
    """Render a report as a stable, human-readable diff."""
    lines = [
        f"snapshot diff: {report['old_dir']} -> {report['new_dir']}",
        f"hash: {report['hash_algorithm']}",
        f"changed: {len(report['changed'])}  added: {len(report['added'])}  "
        f"removed: {len(report['removed'])}",
    ]
    for label, rows in (
        ("changed", report["changed"]),
        ("added", report["added"]),
        ("removed", report["removed"]),
    ):
        lines.append(f"{label}:")
        if not rows:
            lines.append("  (none)")
        for row in rows:
            if label == "changed":
                lines.append(
                    f"  {row['path']}  {row['old_hash']} -> {row['new_hash']}"
                )
            else:
                lines.append(f"  {row['path']}  {row['hash']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_dir", type=Path, help="baseline snapshot directory")
    parser.add_argument("new_dir", type=Path, help="candidate snapshot directory")
    parser.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        default="sha256",
        help="hash algorithm (default: sha256)",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="output format (default: json)",
    )
    parser.add_argument(
        "--fail-on-diff",
        action="store_true",
        help="exit 1 when any changed/added/removed file is found",
    )
    args = parser.parse_args(argv)

    try:
        report = compare(args.old_dir, args.new_dir, args.algorithm)
    except SnapshotError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.format == "text":
        print(format_text(report))
    else:
        print(json.dumps(report, sort_keys=True))
    if args.fail_on_diff and report["has_differences"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
