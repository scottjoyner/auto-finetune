"""Hermetic tests for the pure helpers in src.cost / src.auto_balance.

Everything here runs against in-memory data: the CostTracker is built without
calling its loader, the clock is a fixed stub scoped to ``src.cost``, and the
sampler gets a private ``random.Random`` so the process-wide RNG is never
seeded or advanced. No filesystem, network, DB, GPU, or real-time access.
"""
from __future__ import annotations

import random
import types
from copy import deepcopy
from dataclasses import asdict

import pytest

from src import auto_balance as ab
from src import cost as cost_mod
from src.cost import CostEntry


def _entry(label: str, timestamp: float, *, total: float = 0.0,
           training: float = 0.0, eval_h: float = 0.0,
           cost: float | None = None) -> CostEntry:
    """Build a CostEntry without a tracker (and therefore without I/O)."""
    return CostEntry(
        entry_id=f"run-{timestamp}",
        label=label,
        timestamp=timestamp,
        training_hours=training,
        eval_hours=eval_h,
        total_hours=total,
        cost_usd=cost,
    )


def _tracker(entries=()) -> cost_mod.CostTracker:
    """A CostTracker with entries installed, bypassing __init__/_load."""
    tracker = cost_mod.CostTracker.__new__(cost_mod.CostTracker)
    tracker.costs_path = "/hermetic/not-read-or-written.json"
    tracker.entries = list(entries)
    return tracker


class TestCostPure:
    """Pure cost helpers: dataclass shape and in-memory aggregations."""

    def test_cost_entry_defaults_and_asdict(self):
        entry = CostEntry(entry_id="run-1", label="ssd", timestamp=1.0,
                          training_hours=2.5)

        assert entry.eval_hours is None
        assert entry.total_hours is None
        assert entry.gpu_name is None
        assert entry.cost_usd is None
        assert entry.run_id is None
        assert asdict(entry)["training_hours"] == 2.5
        assert asdict(entry)["total_hours"] is None

    def test_summary_empty_has_count_only(self):
        assert _tracker().get_summary() == {"count": 0}

    def test_summary_aggregates_rounds_and_lists_labels(self):
        entries = [
            _entry("a", 100, training=3.0, total=3.0, cost=1.234),
            _entry("b", 200, training=5.0, total=5.0, cost=2.345),
        ]

        summary = _tracker(entries).get_summary()

        assert summary["count"] == 2
        assert summary["total_hours"] == 8.0
        assert summary["training_hours"] == 8.0
        assert summary["eval_hours"] == 0.0
        assert summary["total_cost_usd"] == 3.58
        assert summary["avg_hours_per_run"] == 4.0
        assert set(summary["labels"]) == {"a", "b"}

    def test_summary_label_filter(self):
        tracker = _tracker([
            _entry("a", 100, total=2.0, training=2.0),
            _entry("b", 200, total=8.0, training=8.0),
        ])

        summary = tracker.get_summary("a")

        assert summary["count"] == 1
        assert summary["total_hours"] == 2.0
        assert set(summary["labels"]) == {"a"}
        assert tracker.get_summary("missing") == {"count": 0}

    def test_by_label_groups_counts_hours_and_last_run(self):
        tracker = _tracker([
            _entry("a", 100, total=1.25),
            _entry("b", 50, total=4.0),
            _entry("a", 300, total=2.5),
        ])

        assert tracker.get_by_label() == {
            "a": {"runs": 2, "total_hours": 3.75, "last_run": 300},
            "b": {"runs": 1, "total_hours": 4.0, "last_run": 50},
        }

    def test_history_filters_label_and_orders_newest_first(self):
        tracker = _tracker([
            _entry("a", 100, total=1.0),
            _entry("b", 150, total=2.0),
            _entry("a", 300, total=3.0),
        ])

        # limit >= number of entries: no truncation, only ordering/filtering.
        assert [e.timestamp for e in tracker.get_history(limit=10)] == [300, 150, 100]
        assert [e.timestamp for e in tracker.get_history("a", limit=10)] == [300, 100]
        assert tracker.get_history("missing") == []

    def test_record_uses_injected_clock_and_computes_total(self, monkeypatch):
        # Patch the module's clock reference only; time.time() globally is left
        # alone. Stub _save so record() performs no filesystem writes.
        monkeypatch.setattr(cost_mod, "time",
                            types.SimpleNamespace(time=lambda: 1700000000.0))
        saved = []
        monkeypatch.setattr(cost_mod.CostTracker, "_save",
                            lambda self: saved.append(list(self.entries)))
        tracker = _tracker()

        entry = tracker.record(label="combined", training_hours=8.5,
                               eval_hours=1.5, gpu_name="stub-gpu")

        assert entry.entry_id == "run-1700000000"
        assert entry.timestamp == 1700000000.0
        assert entry.total_hours == 10.0
        assert entry.gpu_name == "stub-gpu"
        assert tracker.entries == [entry]
        assert saved == [[entry]]

    def test_record_preserves_explicit_values_and_treats_none_as_zero(self, monkeypatch):
        monkeypatch.setattr(cost_mod, "time",
                            types.SimpleNamespace(time=lambda: 42.0))
        monkeypatch.setattr(cost_mod.CostTracker, "_save", lambda self: None)
        tracker = _tracker()

        explicit = tracker.record(entry_id="custom", timestamp=7.0,
                                  label="x", training_hours=99.0,
                                  eval_hours=99.0, total_hours=7.0)
        empty = tracker.record(label="x", training_hours=None, eval_hours=None)

        assert explicit.entry_id == "custom"
        assert explicit.timestamp == 7.0
        assert explicit.total_hours == 7.0
        assert empty.total_hours == 0.0


def _with_private_rng(monkeypatch, seed: int):
    """Give auto_balance its own RNG, leaving the global one untouched."""
    rng = random.Random(seed)
    monkeypatch.setattr(ab, "random", rng)
    return rng


class TestAutoBalancePure:
    """Pure balancing helpers: stats and deterministic weighted sampling."""

    def test_stats_apply_defaults_and_count_kept_dropped(self):
        bucket_map = {
            "s1": {},  # bucket/source/difficulty/keep all defaulted
            "s2": {"bucket": "debug", "source": "hermes",
                   "difficulty": "hard", "keep": False},
            "s3": {"bucket": "debug", "source": "hermes",
                   "difficulty": "hard", "keep": 0},
        }

        assert ab.compute_balance_stats(bucket_map) == {
            "total": 3,
            "by_bucket": {"debug": 2, "mixed": 1},
            "by_source": {"hermes": 2, "unknown": 1},
            "by_difficulty": {"medium": 1, "hard": 2},
            "kept": 1,
            "dropped": 2,
        }

    def test_stats_empty_map(self):
        assert ab.compute_balance_stats({}) == {
            "total": 0,
            "by_bucket": {},
            "by_source": {},
            "by_difficulty": {},
            "kept": 0,
            "dropped": 0,
        }

    def test_stats_do_not_mutate_input(self):
        bucket_map = {"s1": {"bucket": "debug", "keep": True}}
        snapshot = deepcopy(bucket_map)

        ab.compute_balance_stats(bucket_map)

        assert bucket_map == snapshot

    def test_balance_respects_weights_and_does_not_mutate_input(self, monkeypatch):
        bucket_map = {
            f"{bucket}-{i}": {"bucket": bucket, "keep": True}
            for bucket in ("a", "b") for i in range(20)
        }
        snapshot = deepcopy(bucket_map)
        rng = _with_private_rng(monkeypatch, 123)
        global_state_before = random.getstate()

        balanced = ab.balance_buckets(bucket_map, target_size=10,
                                      weights={"a": 3.0, "b": 1.0}, seed=7)

        assert len(balanced["a"]) == 7  # int(10 * 3 / 4)
        assert len(balanced["b"]) == 2  # int(10 * 1 / 4)
        assert all(sid.startswith("a-") for sid in balanced["a"])
        assert all(sid.startswith("b-") for sid in balanced["b"])
        assert len(set(balanced["a"] + balanced["b"])) == 9
        assert bucket_map == snapshot
        assert rng.getstate() != random.Random(123).getstate()
        assert random.getstate() == global_state_before

    def test_balance_is_reproducible_for_a_seed(self, monkeypatch):
        bucket_map = {f"s{i}": {"bucket": "debug"} for i in range(20)}

        _with_private_rng(monkeypatch, 1)
        first = ab.balance_buckets(bucket_map, target_size=8, seed=42)
        _with_private_rng(monkeypatch, 999)  # prior RNG state is irrelevant
        second = ab.balance_buckets(bucket_map, target_size=8, seed=42)

        assert first == second

    def test_balance_different_seeds_change_sample(self, monkeypatch):
        bucket_map = {f"s{i}": {"bucket": "debug"} for i in range(20)}

        _with_private_rng(monkeypatch, 0)
        first = ab.balance_buckets(bucket_map, target_size=8, seed=1)
        _with_private_rng(monkeypatch, 0)
        second = ab.balance_buckets(bucket_map, target_size=8, seed=2)

        assert first != second

    def test_balance_skips_dropped_and_defaults_bucket(self, monkeypatch):
        bucket_map = {
            "kept": {"bucket": "debug", "keep": True},
            "dropped": {"bucket": "debug", "keep": False},
            "defaulted": {},
        }
        _with_private_rng(monkeypatch, 3)

        assert ab.balance_buckets(bucket_map, target_size=100, seed=3) == {
            "debug": ["kept"],
            "mixed": ["defaulted"],
        }

    def test_balance_caps_at_available_sessions(self, monkeypatch):
        bucket_map = {f"s{i}": {"bucket": "debug"} for i in range(3)}
        _with_private_rng(monkeypatch, 4)

        balanced = ab.balance_buckets(bucket_map, target_size=500, seed=4)

        assert balanced == {"debug": ["s0", "s1", "s2"]}
        second = ab.balance_buckets(bucket_map, target_size=500, seed=4)
        assert second == balanced
        assert second["debug"] is not balanced["debug"]  # defensive copy

    def test_balance_unknown_bucket_uses_default_weight(self, monkeypatch):
        bucket_map = {
            **{f"d{i}": {"bucket": "debug"} for i in range(10)},
            **{f"u{i}": {"bucket": "new-bucket"} for i in range(10)},
        }
        _with_private_rng(monkeypatch, 5)

        # Custom weights mention only "debug"; "new-bucket" falls back to 1.0.
        balanced = ab.balance_buckets(bucket_map, target_size=8,
                                      weights={"debug": 3.0}, seed=5)

        assert len(balanced["debug"]) == 6
        assert len(balanced["new-bucket"]) == 2

    def test_balance_all_dropped_returns_empty(self, monkeypatch):
        _with_private_rng(monkeypatch, 6)

        assert ab.balance_buckets(
            {"s1": {"bucket": "debug", "keep": False}}, seed=6,
        ) == {}

    def test_balance_zero_target_keeps_empty_buckets(self, monkeypatch):
        bucket_map = {"s1": {"bucket": "debug"}, "s2": {"bucket": "shell"}}
        _with_private_rng(monkeypatch, 7)

        assert ab.balance_buckets(bucket_map, target_size=0, seed=7) == {
            "debug": [],
            "shell": [],
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
