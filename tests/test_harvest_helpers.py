"""Hermetic coverage for the deterministic helpers in src.harvest.

Scope is deliberately limited to helpers that do not open a DB, contact a
service, read the clock, or drive the scheduler:

  * ``SourceStats`` / ``HarvestPlan`` value types
  * ``_source_id``, ``_plan_id``      (identity / plan fingerprints)
  * ``_promoted_watermark``, ``_source_stat`` (pure state reconciliation)
  * ``_opencode_sources`` / ``_hermes_sources`` (pure config transforms)
  * ``_file_stats`` / ``_load_harvest_state`` (filesystem boundary replaced by
    monkeypatch or tmp_path -- no real session DB is touched)
  * ``plan_harvest``'s pre-I/O argument validation

Live SQLite reads, state writes, and the scheduler argv are already covered by
``test_harvest_runtime.py`` and are intentionally out of scope here.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from src import harvest as H
from src.config import Config


def _stats(name: str, total: int = 0, new: int = 0, label: str = "") -> H.SourceStats:
    """Build a SourceStats value with a stable, distinct identity per name."""
    return H.SourceStats(
        name=name,
        db_path=f"/dbs/{name}.db",
        total_sessions=total,
        last_modified=0.0,
        db_size_bytes=0,
        new_sessions=new,
        last_harvest=0.0,
        days_since_harvest=0.0,
        source_id=f"{name}:/dbs/{name}.db",
        dataset_label=label,
    )


def _plan(batch_labels: list[str], sources: list[H.SourceStats] | None = None) -> H.HarvestPlan:
    return H.HarvestPlan(True, True, sources or [], 0, 0.0, batch_labels, "reason")


# ---------------------------------------------------------------------------
# SourceStats / HarvestPlan value types
# ---------------------------------------------------------------------------


def test_source_stats_defaults():
    stat = H.SourceStats("s", "/db", 3, 1.0, 100, 2, 5.0, 1.5)
    assert stat.error is None
    assert stat.source_id == ""
    assert stat.dataset_label == ""


def test_harvest_plan_defaults_derive_labels_from_batch():
    sources = [_stats("opencode", label="ssd"), _stats("hermes", label="hermes-reasoning")]
    plan = H.HarvestPlan(True, False, sources, 10, 0.5, ["opencode", "hermes"], "why")

    assert plan.harvest_labels == ["opencode", "hermes"]
    assert plan.dataset_labels == ["ssd", "hermes-reasoning"]
    assert plan.plan_id == ""


def test_harvest_plan_explicit_labels_are_preserved():
    # An empty list is explicit, not "unset": only None triggers the defaults.
    plan = H.HarvestPlan(False, False, [], 0, 0.0, ["opencode"], "why",
                         plan_id="plan-1", harvest_labels=[], dataset_labels=["custom"])
    assert plan.harvest_labels == []
    assert plan.dataset_labels == ["custom"]
    assert plan.plan_id == "plan-1"


def test_harvest_plan_unmapped_label_falls_back_to_source_name():
    plan = _plan(["unknown"], [_stats("opencode", label="ssd")])
    assert plan.dataset_labels == ["unknown"]


# ---------------------------------------------------------------------------
# _source_id / _plan_id
# ---------------------------------------------------------------------------


def test_source_id_normalizes_path_and_is_label_independent():
    path = "relative/../dbs/main.db"
    expected = f"opencode:{os.path.realpath(os.path.abspath(path))}"

    assert H._source_id("opencode", path) == expected
    assert H._source_id("opencode", path) == H._source_id("opencode", path)


def test_source_id_distinguishes_name_and_path():
    path = "/dbs/main.db"
    assert H._source_id("opencode", path) != H._source_id("hermes", path)
    assert H._source_id("opencode", path) != H._source_id("opencode", "/dbs/other.db")


def test_plan_id_is_order_independent_and_pinned_to_digest():
    first = _stats("a", 2)
    second = _stats("b", 7)
    snapshot = sorted([("b:/dbs/b.db", 7), ("a:/dbs/a.db", 2)])
    expected = hashlib.sha256(json.dumps(snapshot, separators=(",", ":")).encode()).hexdigest()

    assert H._plan_id([first, second]) == expected
    assert H._plan_id([second, first]) == expected


def test_plan_id_changes_with_identity_or_watermark():
    base = H._plan_id([_stats("a", 2)])
    assert H._plan_id([_stats("a", 3)]) != base
    assert H._plan_id([_stats("b", 2)]) != base
    assert H._plan_id([]) != base


# ---------------------------------------------------------------------------
# _promoted_watermark
# ---------------------------------------------------------------------------


def test_promoted_watermark_empty_state():
    assert H._promoted_watermark({}, "opencode:/dbs/main.db") == (0, 0)


def test_promoted_watermark_takes_max_across_plans():
    identity = "opencode:/dbs/main.db"
    state = {"promoted_plans": {
        "p1": {"promoted_at": 100.0, "sources": {identity: 12}},
        "p2": {"promoted_at": 300.0, "sources": {identity: 9}},
        "p3": {"promoted_at": 500.0, "sources": {"hermes:/dbs/h.db": 999}},
    }}
    assert H._promoted_watermark(state, identity) == (12, 300.0)


def test_promoted_watermark_tolerates_null_fields_and_non_dict_records():
    identity = "opencode:/dbs/main.db"
    state = {"promoted_plans": {
        "bad": None,
        "no-sources": {"promoted_at": 10.0},
        "partial": {"promoted_at": None, "sources": {identity: None}},
    }}
    assert H._promoted_watermark(state, identity) == (0, 0)


# ---------------------------------------------------------------------------
# _source_stat
# ---------------------------------------------------------------------------


def test_source_stat_uses_saved_name_watermark_and_computes_staleness():
    now = 200_000.0
    snapshot = {"total": 55, "last_modified": 12.0, "size": 99}
    state = {"sources": {"opencode": {
        "total_at_harvest": 40, "last_harvest": now - 86400,
    }}}

    stat = H._source_stat("opencode", "/dbs/main.db", snapshot, state, now,
                          dataset_label="custom")

    assert stat.new_sessions == 15
    assert stat.last_harvest == now - 86400
    assert stat.days_since_harvest == pytest.approx(1.0)
    assert stat.source_id == H._source_id("opencode", "/dbs/main.db")
    assert stat.dataset_label == "custom"
    assert (stat.total_sessions, stat.last_modified, stat.db_size_bytes) == (55, 12.0, 99)


def test_source_stat_rejects_name_watermark_from_a_different_db():
    # A legacy name-only watermark must not transfer to a different DB that
    # happens to reuse the display name ("opencode").
    now = 100_000.0
    state = {"sources": {"opencode": {
        "total_at_harvest": 900, "last_harvest": now - 3600,
        "source_id": "opencode:/dbs/old.db",
    }}}

    stat = H._source_stat("opencode", "/dbs/new.db", {"total": 5}, state, now)

    assert stat.new_sessions == 5
    assert stat.last_harvest == 0
    assert stat.days_since_harvest == 999


def test_source_stat_recovers_watermark_from_promoted_plan():
    now = 200_000.0
    identity = H._source_id("opencode", "/dbs/main.db")
    state = {"promoted_plans": {
        "p1": {"promoted_at": now - 10 * 86400, "sources": {identity: 30}},
        "p2": {"promoted_at": now - 2 * 86400, "sources": {identity: 42}},
    }}

    stat = H._source_stat("opencode", "/dbs/main.db", {"total": 50}, state, now)

    assert stat.new_sessions == 8
    assert stat.last_harvest == now - 2 * 86400
    assert stat.days_since_harvest == pytest.approx(2.0)


def test_source_stat_extraction_counts_toward_baseline_without_promotion():
    now = 200_000.0
    identity = H._source_id("opencode", "/dbs/main.db")
    state = {
        "sources": {"opencode": {"total_at_harvest": 10, "last_harvest": now - 86400}},
        "extracted_sources": {identity: {
            "extracted_at": now - 3600, "total_at_extraction": 49,
        }},
    }

    stat = H._source_stat("opencode", "/dbs/main.db", {"total": 50}, state, now)

    assert stat.new_sessions == 1
    assert stat.last_harvest == now - 3600
    assert stat.days_since_harvest == pytest.approx(1 / 24)


def test_source_stat_never_reports_negative_new_sessions():
    now = 100.0
    state = {"sources": {"opencode": {
        "total_at_harvest": 100, "last_harvest": 50.0,
    }}}

    stat = H._source_stat("opencode", "/dbs/main.db", {"total": 20}, state, now)

    assert stat.new_sessions == 0


def test_source_stat_propagates_snapshot_error_and_never_harvested_sentinel():
    snapshot = {"total": 0, "error": "db locked"}
    stat = H._source_stat("hermes", "/dbs/h.db", snapshot, {}, 123_456.0)

    assert stat.error == "db locked"
    assert stat.total_sessions == 0
    assert stat.last_harvest == 0
    assert stat.days_since_harvest == 999


# ---------------------------------------------------------------------------
# _opencode_sources / _hermes_sources
# ---------------------------------------------------------------------------


def test_opencode_sources_main_db_and_enabled_extras():
    cfg = Config({"sources": {"opencode": {
        "db_path": "/dbs/main.db",
        "extra_dbs": [
            {"enabled": True, "path": "/dbs/work.db", "label": "work"},
            {"enabled": True, "path": "/dbs/archive.sqlite"},
            {"enabled": False, "path": "/dbs/off.db"},
            {"enabled": True},
            "not-a-dict",
            None,
        ],
    }}})

    assert H._opencode_sources(cfg) == [
        ("opencode", "/dbs/main.db", "ssd"),
        ("work", "/dbs/work.db", "work"),
        ("archive", "/dbs/archive.sqlite", "archive"),
    ]


def test_opencode_sources_without_main_db_or_config():
    cfg = Config({"sources": {"opencode": {"extra_dbs": [
        {"enabled": True, "path": "/dbs/only.db", "label": ""},
    ]}}})
    assert H._opencode_sources(cfg) == [("only", "/dbs/only.db", "only")]
    assert H._opencode_sources(Config({})) == []


def test_hermes_sources_requires_enabled_flag():
    cfg = Config({"sources": {"hermes": {
        "enabled": False, "state_db": "/dbs/h.db", "dir": "/logs",
    }}})
    assert H._hermes_sources(cfg) == []


def test_hermes_sources_prefers_state_db_then_dir():
    both = Config({"sources": {"hermes": {
        "enabled": True, "state_db": "/dbs/h.db", "dir": "/logs",
    }}})
    assert H._hermes_sources(both) == [("hermes", "/dbs/h.db", "hermes-reasoning")]

    dir_only = Config({"sources": {"hermes": {"enabled": True, "dir": "/logs"}}})
    assert H._hermes_sources(dir_only) == [("hermes", "/logs", "hermes-reasoning")]


def test_hermes_sources_empty_when_nothing_configured():
    assert H._hermes_sources(Config({"sources": {"hermes": {"enabled": True}}})) == []
    assert H._hermes_sources(Config({})) == []


# ---------------------------------------------------------------------------
# _file_stats / _load_harvest_state (filesystem boundary stubbed)
# ---------------------------------------------------------------------------


def test_file_stats_prefers_newest_of_db_and_wal_mtime(monkeypatch):
    db, wal = "/dbs/main.db", "/dbs/main.db-wal"
    exists = {db: True, wal: True}
    times = {db: 100.0, wal: 150.0}
    sizes = {db: 4096, wal: 8192}
    monkeypatch.setattr(H.os.path, "exists", lambda p: p in exists)
    monkeypatch.setattr(H.os.path, "getmtime", lambda p: times[p])
    monkeypatch.setattr(H.os.path, "getsize", lambda p: sizes[p])

    assert H._file_stats(db) == (150.0, 4096)


def test_file_stats_missing_db_reports_zero_size_but_keeps_wal_mtime(monkeypatch):
    db, wal = "/dbs/main.db", "/dbs/main.db-wal"
    exists = {wal: True}
    times = {wal: 75.0}
    monkeypatch.setattr(H.os.path, "exists", lambda p: p in exists)
    monkeypatch.setattr(H.os.path, "getmtime", lambda p: times[p])
    monkeypatch.setattr(H.os.path, "getsize", lambda p: pytest.fail("no db to size"))

    assert H._file_stats(db) == (75.0, 0)


def test_file_stats_missing_db_and_wal_is_zero(monkeypatch):
    monkeypatch.setattr(H.os.path, "exists", lambda p: False)
    monkeypatch.setattr(H.os.path, "getmtime", lambda p: pytest.fail("no file to stat"))
    monkeypatch.setattr(H.os.path, "getsize", lambda p: pytest.fail("no file to size"))

    assert H._file_stats("/dbs/missing.db") == (0, 0)


def test_load_harvest_state_missing_file_returns_fresh_schema(tmp_path):
    assert H._load_harvest_state(str(tmp_path / "absent.json")) == {
        "schema_version": 1, "sources": {},
    }


def test_load_harvest_state_upgrades_flat_legacy_shape(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({
        "opencode": {"total_at_harvest": 5},
        "note": "not a source",
        "count": 3,
    }))

    assert H._load_harvest_state(str(path)) == {
        "schema_version": 1,
        "sources": {"opencode": {"total_at_harvest": 5}},
    }


def test_load_harvest_state_preserves_current_schema(tmp_path):
    payload = {"schema_version": 3, "sources": {"opencode": {"total_at_harvest": 7}},
               "promoted_plans": {"p1": {"promoted_at": 1.0}}}
    path = tmp_path / "state.json"
    path.write_text(json.dumps(payload))

    assert H._load_harvest_state(str(path)) == payload


# ---------------------------------------------------------------------------
# plan_harvest argument validation (happens before any source inspection)
# ---------------------------------------------------------------------------


def test_plan_harvest_rejects_nonpositive_thresholds():
    cfg = Config({})
    with pytest.raises(ValueError, match="min_new_sessions must be positive"):
        H.plan_harvest(cfg, min_new_sessions=0)
    with pytest.raises(ValueError, match="max_batch_hours must be positive"):
        H.plan_harvest(cfg, max_batch_hours=0)
