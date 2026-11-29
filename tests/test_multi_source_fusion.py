"""Hermetic tests for src.multi_source_fusion pure functions.

Everything below uses tmp_path for fixture data and output files: no config
file, database, network, or other ambient state is needed.
"""
from __future__ import annotations

import json

from src.multi_source_fusion import (
    FusionStats,
    freshness_weighted_fuse,
    fuse_sources,
    load_source,
)


def _write_jsonl(path, *rows):
    """Write JSONL rows to path, returning the path."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --- FusionStats -----------------------------------------------------------

def test_fusion_stats_defaults_are_independent():
    stats = FusionStats()
    assert stats.sources == []
    assert stats.input_counts == {}
    assert stats.output_count == 0
    assert stats.duplicates_removed == 0
    assert stats.quality_filtered == 0
    assert stats.fusion_time == 0.0

    other = FusionStats()
    other.sources.append("opencode")
    other.input_counts["opencode"] = 1
    assert stats.sources == []
    assert stats.input_counts == {}


# --- load_source -----------------------------------------------------------

def test_load_source_returns_empty_when_no_file(tmp_path):
    assert load_source("opencode", str(tmp_path)) == []


def test_load_source_prefers_train_dot_source_pattern(tmp_path):
    _write_jsonl(tmp_path / "train.opencode.jsonl", {"id": "dot"})
    _write_jsonl(tmp_path / "train_opencode.jsonl", {"id": "underscore"})
    _write_jsonl(tmp_path / "opencode.jsonl", {"id": "bare"})

    assert load_source("opencode", str(tmp_path)) == [{"id": "dot"}]


def test_load_source_falls_back_to_underscore_then_bare_pattern(tmp_path):
    _write_jsonl(tmp_path / "train_opencode.jsonl", {"id": "underscore"})
    _write_jsonl(tmp_path / "opencode.jsonl", {"id": "bare"})
    assert load_source("opencode", str(tmp_path)) == [{"id": "underscore"}]

    (tmp_path / "train_opencode.jsonl").unlink()
    assert load_source("opencode", str(tmp_path)) == [{"id": "bare"}]


def test_load_source_skips_blank_and_malformed_lines(tmp_path):
    path = tmp_path / "hermes.jsonl"
    path.write_text(
        json.dumps({"id": 1}) + "\n"
        + "\n"
        + "   \n"
        + "{not json}\n"
        + json.dumps({"id": 2}) + "\n",
        encoding="utf-8",
    )
    assert load_source("hermes", str(tmp_path)) == [{"id": 1}, {"id": 2}]


def test_load_source_preserves_order_and_record_shape(tmp_path):
    rows = [
        {"source": "neo4j-traces", "session_id": "trace_a", "messages": []},
        {"source": "neo4j-traces", "session_id": "trace_b", "messages": []},
    ]
    _write_jsonl(tmp_path / "train.neo4j-traces.jsonl", *rows)
    assert load_source("neo4j-traces", str(tmp_path)) == rows


# --- fuse_sources ----------------------------------------------------------

def test_fuse_sources_combines_sources_in_order_and_reports_stats(tmp_path):
    a_rows = [{"id": "a1"}, {"id": "a2"}]
    b_rows = [{"id": "b1"}]
    _write_jsonl(tmp_path / "a.jsonl", *a_rows)
    _write_jsonl(tmp_path / "b.jsonl", *b_rows)
    out = tmp_path / "fused.jsonl"

    stats = fuse_sources(["a", "b"], str(tmp_path), str(out))

    assert _read_jsonl(out) == a_rows + b_rows
    assert stats.sources == ["a", "b"]
    assert stats.input_counts == {"a": 2, "b": 1}
    assert stats.output_count == 3
    assert stats.duplicates_removed == 0
    assert stats.quality_filtered == 0
    assert stats.fusion_time >= 0.0


def test_fuse_sources_counts_missing_source_as_zero(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", {"id": "a1"})
    out = tmp_path / "fused.jsonl"

    stats = fuse_sources(["a", "missing"], str(tmp_path), str(out))

    assert stats.input_counts == {"a": 1, "missing": 0}
    assert _read_jsonl(out) == [{"id": "a1"}]


def test_fuse_sources_dedups_across_sources(tmp_path):
    row = {"id": "shared"}
    _write_jsonl(tmp_path / "a.jsonl", row, {"id": "a-only"})
    _write_jsonl(tmp_path / "b.jsonl", row, {"id": "b-only"})
    out = tmp_path / "fused.jsonl"

    stats = fuse_sources(["a", "b"], str(tmp_path), str(out))

    assert _read_jsonl(out) == [row, {"id": "a-only"}, {"id": "b-only"}]
    assert stats.duplicates_removed == 1
    assert stats.output_count == 3


def test_fuse_sources_dedup_can_be_disabled(tmp_path):
    row = {"id": "shared"}
    _write_jsonl(tmp_path / "a.jsonl", row)
    _write_jsonl(tmp_path / "b.jsonl", row)
    out = tmp_path / "fused.jsonl"

    stats = fuse_sources(["a", "b"], str(tmp_path), str(out), dedup=False)

    assert _read_jsonl(out) == [row, row]
    assert stats.duplicates_removed == 0
    assert stats.output_count == 2


def test_fuse_sources_dedup_ignores_dict_key_order(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", {"a": 1, "b": 2, "c": 3})
    _write_jsonl(tmp_path / "b.jsonl", {"c": 3, "b": 2, "a": 1})
    out = tmp_path / "fused.jsonl"

    stats = fuse_sources(["a", "b"], str(tmp_path), str(out))

    assert stats.duplicates_removed == 1
    assert stats.output_count == 1


def test_fuse_sources_quality_filter_requires_two_messages(tmp_path):
    short = {"id": "short", "messages": [{"role": "user", "content": "hi"}]}
    empty = {"id": "empty", "messages": []}
    missing = {"id": "missing"}
    good = {"id": "good", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]}
    _write_jsonl(tmp_path / "a.jsonl", short, empty, missing, good)
    out = tmp_path / "fused.jsonl"

    stats = fuse_sources(["a"], str(tmp_path), str(out), min_quality=0.5)

    assert _read_jsonl(out) == [good]
    assert stats.quality_filtered == 3
    assert stats.output_count == 1


def test_fuse_sources_quality_filter_off_by_default(tmp_path):
    short = {"id": "short", "messages": []}
    _write_jsonl(tmp_path / "a.jsonl", short)
    out = tmp_path / "fused.jsonl"

    stats = fuse_sources(["a"], str(tmp_path), str(out))

    assert _read_jsonl(out) == [short]
    assert stats.quality_filtered == 0


def test_fuse_sources_creates_output_directory(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", {"id": "a1"})
    out = tmp_path / "nested" / "dir" / "fused.jsonl"

    stats = fuse_sources(["a"], str(tmp_path), str(out))

    assert out.is_file()
    assert stats.output_count == 1


# --- freshness_weighted_fuse ----------------------------------------------

def test_freshness_weighted_fuse_defaults_to_one_copy(tmp_path):
    a_rows = [{"id": "a1"}]
    b_rows = [{"id": "b1"}]
    _write_jsonl(tmp_path / "a.jsonl", *a_rows)
    _write_jsonl(tmp_path / "b.jsonl", *b_rows)
    out = tmp_path / "weighted.jsonl"

    stats = freshness_weighted_fuse(["a", "b"], str(tmp_path), str(out))

    assert _read_jsonl(out) == a_rows + b_rows
    assert stats.input_counts == {"a": 1, "b": 1}
    assert stats.output_count == 2
    assert stats.duplicates_removed == 0


def test_freshness_weighted_fuse_repeats_by_weight(tmp_path):
    a_row = {"id": "fresh"}
    b_row = {"id": "stale"}
    _write_jsonl(tmp_path / "a.jsonl", a_row)
    _write_jsonl(tmp_path / "b.jsonl", b_row)
    out = tmp_path / "weighted.jsonl"

    stats = freshness_weighted_fuse(
        ["a", "b"], str(tmp_path), str(out), weights={"a": 3.0, "b": 2.0}
    )

    assert _read_jsonl(out) == [a_row] * 3 + [b_row] * 2
    assert stats.output_count == 5


def test_freshness_weighted_fuse_clamps_weights_below_one_to_one_copy(tmp_path):
    """A weight below one must not drop the source's records entirely."""
    row = {"id": "a1"}
    _write_jsonl(tmp_path / "a.jsonl", row)
    out = tmp_path / "weighted.jsonl"

    for weight in (0.0, 0.4, -2.0):
        stats = freshness_weighted_fuse(
            ["a"], str(tmp_path), str(out), weights={"a": weight}
        )
        assert _read_jsonl(out) == [row]
        assert stats.output_count == 1


def test_freshness_weighted_fuse_truncates_fractional_weight(tmp_path):
    row = {"id": "a1"}
    _write_jsonl(tmp_path / "a.jsonl", row)
    out = tmp_path / "weighted.jsonl"

    stats = freshness_weighted_fuse(
        ["a"], str(tmp_path), str(out), weights={"a": 2.9}
    )

    assert _read_jsonl(out) == [row, row]
    assert stats.output_count == 2


def test_freshness_weighted_fuse_unknown_source_uses_weight_one(tmp_path):
    row = {"id": "b1"}
    _write_jsonl(tmp_path / "b.jsonl", row)
    out = tmp_path / "weighted.jsonl"

    stats = freshness_weighted_fuse(
        ["b"], str(tmp_path), str(out), weights={"a": 5.0}
    )

    assert _read_jsonl(out) == [row]
    assert stats.output_count == 1


def test_freshness_weighted_fuse_dedups_before_weighting(tmp_path):
    row = {"id": "shared"}
    _write_jsonl(tmp_path / "a.jsonl", row)
    _write_jsonl(tmp_path / "b.jsonl", row)
    out = tmp_path / "weighted.jsonl"

    stats = freshness_weighted_fuse(
        ["a", "b"], str(tmp_path), str(out), weights={"a": 3.0, "b": 5.0}
    )

    # The first occurrence decides how many copies survive; the later copy is
    # dropped before weighting rather than adding five more rows.
    assert _read_jsonl(out) == [row] * 3
    assert stats.duplicates_removed == 1
    assert stats.output_count == 3


def test_freshness_weighted_fuse_creates_output_directory(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", {"id": "a1"})
    out = tmp_path / "nested" / "dir" / "weighted.jsonl"

    stats = freshness_weighted_fuse(["a"], str(tmp_path), str(out))

    assert out.is_file()
    assert stats.output_count == 1
