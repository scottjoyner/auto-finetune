#!/usr/bin/env python3
"""Read-only SHA256 inventory of the /home/scott/ci/sensorgraft-* snapshots.

Walks every snapshot directory, hashes every regular file, and emits a
deterministic manifest as JSON (stdout by default, or --out). Symlinks and
special files are never followed; an unreadable file is recorded in "errors"
and makes the manifest "complete": false (a partial inventory is never
silently presented as a full one).

This is an integrity snapshot, not a restore/authorization receipt: it never
modifies, repairs, or promotes anything in the walked directories.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/home/scott/ci")
DEFAULT_PATTERN = "sensorgraft-*"
CHUNK = 1024 * 1024


def regular_file(path: Path) -> bool:
    """True only for a plain regular file; reject links, dirs and specials."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_snapshot(snapshot: Path, skip: set[Path]) -> tuple[list[dict], list[dict], int]:
    """Return (file rows, errors, total_bytes) for one snapshot directory."""
    rows: list[dict] = []
    errors: list[dict] = []
    total = 0
    for path in sorted(snapshot.rglob("*"), key=lambda p: p.relative_to(snapshot).as_posix()):
        if path.is_symlink():
            continue
        if not regular_file(path):
            continue
        if path in skip:
            continue
        relative = path.relative_to(snapshot).as_posix()
        try:
            size = path.stat().st_size
            digest = sha256_file(path)
        except OSError as exc:
            errors.append({"path": relative, "error": type(exc).__name__})
            continue
        rows.append({"path": relative, "bytes": size, "sha256": digest})
        total += size
    return rows, errors, total


def rows_digest(rows: list[dict]) -> str:
    """Stable digest over a snapshot's file rows, independent of JSON formatting."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(f"{row['path']}\0{row['bytes']}\0{row['sha256']}\n".encode("utf-8"))
    return digest.hexdigest()


def build_manifest(
    root: Path = DEFAULT_ROOT,
    pattern: str = DEFAULT_PATTERN,
    snapshots: list[str] | None = None,
    skip: set[Path] | None = None,
) -> dict:
    skip = skip or set()
    found = sorted(
        (p for p in root.glob(pattern) if p.is_dir() and not p.is_symlink()),
        key=lambda p: p.name,
    )
    if snapshots is not None:
        wanted = set(snapshots)
        found = [p for p in found if p.name in wanted]

    entries = []
    errors: list[dict] = []
    file_count = 0
    total_bytes = 0
    for snapshot in found:
        rows, snapshot_errors, size = hash_snapshot(snapshot, skip)
        entries.append({
            "name": snapshot.name,
            "path": str(snapshot),
            "file_count": len(rows),
            "total_bytes": size,
            "sha256": rows_digest(rows),
            "files": rows,
        })
        errors.extend({"snapshot": snapshot.name, **error} for error in snapshot_errors)
        file_count += len(rows)
        total_bytes += size

    return {
        "schema_version": 1,
        "kind": "sensorgraft_snapshot_hash_manifest",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": str(root),
        "pattern": pattern,
        "read_only": True,
        "complete": not errors,
        "snapshot_count": len(entries),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "snapshots": entries,
        "errors": errors,
    }


def write_manifest(manifest: dict, out: Path | None) -> None:
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if out is None:
        sys.stdout.write(text)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, out)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="directory to scan (default: %(default)s)")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN,
                        help="snapshot directory glob (default: %(default)s)")
    parser.add_argument("--snapshot", action="append", dest="snapshots",
                        help="restrict to this snapshot name (repeatable)")
    parser.add_argument("--out", type=Path, help="write manifest here instead of stdout")
    args = parser.parse_args()

    skip = {args.out.resolve()} if args.out is not None else set()
    manifest = build_manifest(
        root=args.root, pattern=args.pattern, snapshots=args.snapshots, skip=skip
    )
    write_manifest(manifest, args.out)
    if args.out is not None:
        print(
            f"[sensorgraft-hash] wrote {args.out}: "
            f"{manifest['snapshot_count']} snapshots, "
            f"{manifest['file_count']} files, "
            f"{manifest['total_bytes']} bytes, "
            f"complete={manifest['complete']}",
            file=sys.stderr,
        )
    return 0 if manifest["complete"] else 74


if __name__ == "__main__":
    raise SystemExit(main())
