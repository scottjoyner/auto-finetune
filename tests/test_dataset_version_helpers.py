"""Hermetic tests for the pure helpers in dataset_version.

The in-memory query helpers are exercised by injecting version records
directly, so no versions file or real clock is involved. The hashing helpers
are exercised against deterministic bytes in pytest's isolated tmp_path.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict

import pytest

from src import dataset_version as DV
from src.dataset_version import DatasetVersion, DatasetVersioner


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _version(version_id: str, label: str = "default", created_at: float = 0.0,
             **overrides) -> DatasetVersion:
    """Build a version record with sensible defaults; no filesystem access."""
    fields = {
        "version_id": version_id,
        "label": label,
        "created_at": created_at,
        "content_hash": f"hash-{version_id}",
        "num_examples": 0,
        "total_bytes": 0,
        "num_files": 0,
        "source_dir": "/unused/by/pure-helpers",
        "parent_versions": [],
    }
    fields.update(overrides)
    return DatasetVersion(**fields)


def _versioner(*versions: DatasetVersion) -> DatasetVersioner:
    """Build a DatasetVersioner without running __init__ (no disk I/O)."""
    versioner = DatasetVersioner.__new__(DatasetVersioner)
    versioner.versions_path = "/nonexistent/dataset-versions.json"
    versioner.versions = {v.version_id: v for v in versions}
    return versioner


def test_dataset_version_defaults_and_asdict():
    version = _version("v1", description="hello", tags=["a", "b"])
    assert version.description == "hello"
    assert version.tags == ["a", "b"]

    plain = _version("v2")
    assert plain.description is None
    assert plain.tags is None

    data = asdict(plain)
    assert data["version_id"] == "v2"
    assert data["parent_versions"] == []
    assert set(data) == {
        "version_id", "label", "created_at", "content_hash", "num_examples",
        "total_bytes", "num_files", "source_dir", "parent_versions",
        "description", "tags",
    }


def test_get_version_found_and_missing():
    versioner = _versioner(_version("v1"))
    assert versioner.get_version("v1").version_id == "v1"
    assert versioner.get_version("nope") is None


def test_get_latest_empty_and_label_mismatch():
    assert _versioner().get_latest() is None
    versioner = _versioner(_version("v1", label="other"))
    assert versioner.get_latest("missing-label") is None


def test_get_latest_uses_created_at_not_insertion_order():
    old = _version("old", label="train", created_at=100.0)
    new = _version("new", label="train", created_at=300.0)
    other = _version("other", label="eval", created_at=999.0)
    versioner = _versioner(new, other, old)  # deliberately interleaved

    assert versioner.get_latest().version_id == "other"
    assert versioner.get_latest("train").version_id == "new"
    assert versioner.get_latest("eval").version_id == "other"


def test_get_latest_tie_breaks_on_first_encountered():
    a = _version("a", created_at=5.0)
    b = _version("b", created_at=5.0)
    assert _versioner(a, b).get_latest().version_id == "a"
    assert _versioner(b, a).get_latest().version_id == "b"


def test_list_versions_sorted_newest_first_and_filtered():
    old = _version("old", label="train", created_at=100.0)
    new = _version("new", label="train", created_at=300.0)
    mid = _version("mid", label="eval", created_at=200.0)
    versioner = _versioner(old, new, mid)

    assert [v.version_id for v in versioner.list_versions()] == ["new", "mid", "old"]
    assert [v.version_id for v in versioner.list_versions("train")] == ["new", "old"]
    assert [v.version_id for v in versioner.list_versions("eval")] == ["mid"]
    assert versioner.list_versions("unknown") == []
    assert _versioner().list_versions() == []


def test_diff_same_content_zero_deltas():
    v1 = _version("v1", content_hash="same", num_examples=4, total_bytes=80)
    v2 = _version("v2", content_hash="same", num_examples=4, total_bytes=80)
    diff = _versioner(v1, v2).diff("v1", "v2")

    assert diff["v1"] == "v1"
    assert diff["v2"] == "v2"
    assert diff["same_content"] is True
    assert diff["num_examples"] == {"v1": 4, "v2": 4, "delta": 0}
    assert diff["total_bytes"] == {"v1": 80, "v2": 80, "delta": 0}
    assert diff["created_at"] == {"v1": v1.created_at, "v2": v2.created_at}


def test_diff_different_content_and_signed_deltas():
    v1 = _version("v1", content_hash="aaa", num_examples=5, total_bytes=100,
                  created_at=1.0)
    v2 = _version("v2", content_hash="bbb", num_examples=3, total_bytes=40,
                  created_at=2.0)
    diff = _versioner(v1, v2).diff("v1", "v2")

    assert diff["same_content"] is False
    assert diff["num_examples"]["delta"] == -2
    assert diff["total_bytes"]["delta"] == -60
    assert diff["created_at"] == {"v1": 1.0, "v2": 2.0}

    # Direction matters: the same pair in reverse flips the sign.
    assert _versioner(v1, v2).diff("v2", "v1")["num_examples"]["delta"] == 2


@pytest.mark.parametrize("v1_id,v2_id", [("missing", "v1"), ("v1", "missing"),
                                          ("missing", "missing")])
def test_diff_missing_version(v1_id, v2_id):
    versioner = _versioner(_version("v1"))
    assert versioner.diff(v1_id, v2_id) == {"error": "version not found"}


def test_diff_does_not_mutate_records():
    v1 = _version("v1", num_examples=1)
    v2 = _version("v2", num_examples=2)
    before = (asdict(v1), asdict(v2))
    _versioner(v1, v2).diff("v1", "v2")
    assert (asdict(v1), asdict(v2)) == before


def test_hash_file_matches_sha256(tmp_path):
    versioner = _versioner()
    data = b"the quick brown fox\n"
    path = tmp_path / "sample.jsonl"
    path.write_bytes(data)

    assert versioner._hash_file(str(path)) == _sha(data)


def test_hash_file_empty_file(tmp_path):
    path = tmp_path / "empty"
    path.write_bytes(b"")
    assert _versioner()._hash_file(str(path)) == _sha(b"")


def test_hash_directory_counts_and_combined_digest(tmp_path):
    (tmp_path / "train.jsonl").write_bytes(b"alpha")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "notes.txt").write_bytes(b"beta")

    combined, total_bytes, num_files = _versioner()._hash_directory(str(tmp_path))

    # rglob yields "nested" before "train.jsonl", so the nested file hashes
    # first even though the root file was created first.
    expected_parts = [
        f"notes.txt:{_sha(b'beta')}",
        f"train.jsonl:{_sha(b'alpha')}",
    ]
    assert combined == _sha("|".join(expected_parts).encode())
    assert total_bytes == 9
    assert num_files == 2


def test_hash_directory_empty(tmp_path):
    target = tmp_path / "empty-dir"
    target.mkdir()
    combined, total_bytes, num_files = _versioner()._hash_directory(str(target))
    assert combined == _sha(b"")
    assert (total_bytes, num_files) == (0, 0)


def test_hash_directory_independent_of_creation_order(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for parent, order in ((first, ["a", "b"]), (second, ["b", "a"])):
        for name in order:
            (parent / name).write_bytes(name.encode())

    assert _versioner()._hash_directory(str(first)) == \
        _versioner()._hash_directory(str(second))


def test_create_version_id_collision_counter_is_deterministic(tmp_path, monkeypatch):
    """Second version in the same second gets a -1 suffix, without sleeping."""
    class _FrozenClock:
        @staticmethod
        def strftime(fmt):
            return "20240101-000000"

        @staticmethod
        def time():
            return 12345.0

    monkeypatch.setattr(DV, "time", _FrozenClock)

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "train.jsonl").write_text(
        '{"text": "one"}\n\n  \n{"text": "two"}\n'
    )

    versioner = _versioner()
    saved = []
    monkeypatch.setattr(versioner, "_hash_directory",
                        lambda dir_path: ("deadbeef", 7, 1))
    monkeypatch.setattr(versioner, "_save", lambda: saved.append(True))

    v1 = versioner.create_version(str(dataset_dir), "train", tags=["x"],
                                  parent_versions=["root"])
    v2 = versioner.create_version(str(dataset_dir), "train")

    assert v1.version_id == "v20240101-000000"
    assert v2.version_id == "v20240101-000000-1"
    assert v1.created_at == v2.created_at == 12345.0
    assert v1.content_hash == "deadbeef"
    assert (v1.total_bytes, v1.num_files, v1.num_examples) == (7, 1, 2)
    assert v1.source_dir == str(dataset_dir)
    assert v1.tags == ["x"]
    assert v1.parent_versions == ["root"]
    assert v2.tags is None
    assert v2.parent_versions == []
    assert saved == [True, True]
