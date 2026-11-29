"""Hermetic tests for the pure/query helpers in src.registry.

Nothing here touches a real clock, network, DB, GPU, subprocess, environment
variable or a path outside pytest's ``tmp_path``: ``src.registry.time`` is
replaced with a controllable counter, and the read-only helpers are driven
through an in-memory ``_put`` helper so they need no I/O at all. The few
persistence/CLI cases stay hermetic by pointing them at the same temp tree.

This complements tests/test_autoharvest.py, which only checks the happy path of
register / get_latest / lineage / prune.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict

import pytest

from src import registry as R
from src.config import Config
from src.registry import ModelEntry, ModelRegistry


class _Clock:
    """Deterministic stand-in for the time module (a counter, not a clock)."""

    def __init__(self, start: float = 1000.0, step: float = 1.0):
        self.now = start
        self.step = step

    def time(self) -> float:
        value = self.now
        self.now += self.step
        return value


@pytest.fixture
def clock(monkeypatch):
    """Patch only src.registry's module-global `time`; never the real time module."""
    c = _Clock()
    monkeypatch.setattr(R, "time", c)
    return c


@pytest.fixture
def reg(tmp_path, clock):
    return ModelRegistry(str(tmp_path / "storage"))


def _put(reg, model_id, *, label="L", version=1, created_at=1000.0, **fields):
    """Insert an entry straight into the in-memory map: no disk, no clock."""
    entry = ModelEntry(
        model_id=model_id, label=label, version=version,
        checkpoint_path=f"/ckpt/{model_id}", created_at=created_at, **fields,
    )
    reg.models[model_id] = entry
    return entry


def _cli_cfg(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir(exist_ok=True)
    return Config(raw={"paths": {"analysis_dir": str(analysis)}})


def _cli_registry(cfg):
    return ModelRegistry(os.path.join(cfg.path("analysis_dir"), "registry"))


# --------------------------------------------------------------------------- #
# ModelEntry -- the serialized record's field contract
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("field", [
    "train_loss", "eval_loss", "tool_exact_match", "dataset_label",
    "dataset_size", "base_model", "parent_model", "deployed_to",
    "adapter_path", "merged_path", "report_path",
])
def test_model_entry_optional_fields_default_to_none(field):
    e = ModelEntry(model_id="m", label="L", version=1, checkpoint_path="/c",
                   created_at=1.0)
    assert getattr(e, field) is None


def test_model_entry_status_defaults_to_trained():
    e = ModelEntry(model_id="m", label="L", version=1, checkpoint_path="/c",
                   created_at=1.0)
    assert e.status == "trained"


def test_asdict_roundtrips_every_field():
    kwargs = dict(
        model_id="m", label="L", version=3, checkpoint_path="/c", created_at=7.5,
        train_loss=0.1, eval_loss=0.2, tool_exact_match=0.3,
        dataset_label="ds", dataset_size=99, base_model="base", parent_model="p",
        status="deployed", deployed_to=["node1", "node2"],
        adapter_path="/a", merged_path="/merged", report_path="/r",
    )
    assert asdict(ModelEntry(**kwargs)) == kwargs


# --------------------------------------------------------------------------- #
# Construction / _load
# --------------------------------------------------------------------------- #

def test_registry_path_uses_the_registry_file_constant(tmp_path):
    reg = ModelRegistry(str(tmp_path / "store"))
    assert reg.registry_path == os.path.join(str(tmp_path / "store"),
                                             R.REGISTRY_FILE)
    assert R.REGISTRY_FILE == "model-registry.json"


def test_missing_file_produces_an_empty_registry(reg):
    assert not os.path.exists(reg.registry_path)
    assert reg.models == {}


def test_load_fills_dataclass_defaults_for_partial_records(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    (store / R.REGISTRY_FILE).write_text(json.dumps({
        "m": {"model_id": "m", "label": "L", "version": 1,
              "checkpoint_path": "/c", "created_at": 42.0},
    }))
    entry = ModelRegistry(str(store)).get("m")
    assert entry.status == "trained"
    assert entry.eval_loss is None
    assert entry.adapter_path is None


def test_corrupt_registry_json_fails_loudly(tmp_path):
    # Silently starting empty would make every later query answer "no models".
    store = tmp_path / "store"
    store.mkdir()
    (store / R.REGISTRY_FILE).write_text('{"m": {"model_id"')
    with pytest.raises(json.JSONDecodeError):
        ModelRegistry(str(store))


# --------------------------------------------------------------------------- #
# get / get_latest -- pure lookups
# --------------------------------------------------------------------------- #

def test_get_returns_the_identical_entry_or_none(reg):
    e = _put(reg, "m")
    assert reg.get("m") is e
    assert reg.get("absent") is None


def test_get_latest_picks_highest_version_not_newest_timestamp(reg):
    _put(reg, "old-high", version=5, created_at=10.0)
    _put(reg, "new-low", version=2, created_at=9999.0)
    assert reg.get_latest("L").model_id == "old-high"


@pytest.mark.parametrize("status", ["trained", "deployed", "failed", "archived"])
def test_get_latest_ignores_status(reg, status):
    _put(reg, "a", version=1, status=status)
    _put(reg, "b", version=2, status="failed")
    assert reg.get_latest("L").model_id == "b"


def test_get_latest_is_label_scoped(reg):
    _put(reg, "a9", label="A", version=9)
    _put(reg, "b1", label="B", version=1)
    assert reg.get_latest("A").model_id == "a9"
    assert reg.get_latest("B").model_id == "b1"


def test_get_latest_none_for_unknown_label(reg):
    _put(reg, "m")
    assert reg.get_latest("missing") is None


def test_get_latest_equal_versions_keep_first_inserted(reg):
    first = _put(reg, "first", version=3)
    _put(reg, "second", version=3)
    assert reg.get_latest("L") is first


# --------------------------------------------------------------------------- #
# get_active / set_active
# --------------------------------------------------------------------------- #

def test_get_active_none_when_nothing_is_active(reg):
    _put(reg, "a", status="deployed")
    assert reg.get_active() is None


def test_get_active_returns_the_first_active_in_insertion_order(reg):
    first = _put(reg, "first", status="active")
    _put(reg, "second", status="active")
    assert reg.get_active() is first


@pytest.mark.parametrize("status", ["Active", "ACTIVE", "active ", " deployed"])
def test_get_active_requires_an_exact_lowercase_status(reg, status):
    _put(reg, "m", status=status)
    assert reg.get_active() is None


def test_set_active_demotes_the_previous_active_to_deployed(reg):
    old = _put(reg, "old", status="active")
    new = _put(reg, "new", status="deployed")
    reg.set_active("new")
    assert old.status == "deployed"
    assert new.status == "active"
    assert reg.get_active() is new


def test_set_active_leaves_other_statuses_untouched(reg):
    trained = _put(reg, "trained", status="trained")
    failed = _put(reg, "failed", status="failed")
    archived = _put(reg, "archived", status="archived")
    target = _put(reg, "target", status="trained")
    reg.set_active("target")
    assert (trained.status, failed.status, archived.status) == (
        "trained", "failed", "archived",
    )
    assert target.status == "active"


def test_set_active_unknown_id_still_demotes_the_current_active(reg):
    old = _put(reg, "old", status="active")
    reg.set_active("does-not-exist")
    assert old.status == "deployed"
    assert reg.get("does-not-exist") is None
    # Note: set_active skips _save() when the id is unknown, so this in-memory
    # demotion is deliberately not asserted to survive a reload.


# --------------------------------------------------------------------------- #
# update
# --------------------------------------------------------------------------- #

def test_update_sets_known_fields(reg):
    e = _put(reg, "m")
    reg.update("m", eval_loss=0.25, status="deployed", deployed_to=["node1"])
    assert e.eval_loss == 0.25
    assert e.status == "deployed"
    assert e.deployed_to == ["node1"]


def test_update_unknown_model_id_raises_key_error(reg):
    with pytest.raises(KeyError, match="model nope not found"):
        reg.update("nope", status="active")


def test_update_ignores_unknown_field_names(reg):
    # hasattr() guard: an unrecognized kwarg must not crash or create an attr.
    e = _put(reg, "m")
    reg.update("m", status="active", typo_field="x")
    assert e.status == "active"
    assert not hasattr(e, "typo_field")


def test_update_persists_to_disk(reg, tmp_path):
    _put(reg, "m")
    reg.update("m", tool_exact_match=0.9, status="active")
    reloaded = ModelRegistry(str(tmp_path / "storage")).get("m")
    assert reloaded.tool_exact_match == 0.9
    assert reloaded.status == "active"


# --------------------------------------------------------------------------- #
# list_models -- pure filter + sort
# --------------------------------------------------------------------------- #

def test_list_models_empty(reg):
    assert reg.list_models() == []
    assert reg.list_models("anything") == []


def test_list_models_sorts_by_created_at_then_version(reg):
    _put(reg, "old-v9", version=9, created_at=10.0)
    _put(reg, "new-v1", version=1, created_at=30.0)
    _put(reg, "new-v3", version=3, created_at=30.0)
    _put(reg, "old-v2", version=2, created_at=10.0)
    assert [m.model_id for m in reg.list_models()] == [
        "new-v3", "new-v1", "old-v9", "old-v2",
    ]


def test_list_models_filters_by_label(reg):
    _put(reg, "a1", label="A", created_at=10.0)
    _put(reg, "b1", label="B", created_at=30.0)
    _put(reg, "a2", label="A", created_at=20.0)
    assert [m.model_id for m in reg.list_models("A")] == ["a2", "a1"]
    assert reg.list_models("missing") == []


def test_list_models_returns_a_detached_list(reg):
    e = _put(reg, "m")
    result = reg.list_models()
    result.append("sentinel")
    result.clear()
    assert reg.list_models() == [e]


# --------------------------------------------------------------------------- #
# get_lineage -- pure parent-chain walk
# --------------------------------------------------------------------------- #

def test_get_lineage_unknown_id_returns_empty(reg):
    assert reg.get_lineage("nope") == []


def test_get_lineage_single_entry(reg):
    e = _put(reg, "solo")
    assert reg.get_lineage("solo") == [e]


def test_get_lineage_walks_self_parent_grandparent_in_order(reg):
    grandparent = _put(reg, "g", parent_model=None)
    parent = _put(reg, "p", parent_model="g")
    child = _put(reg, "c", parent_model="p")
    assert reg.get_lineage("c") == [child, parent, grandparent]


def test_get_lineage_stops_cleanly_at_a_missing_parent(reg):
    child = _put(reg, "c", parent_model="not-registered")
    assert reg.get_lineage("c") == [child]


def test_get_lineage_includes_archived_ancestors(reg):
    old = _put(reg, "old", status="archived")
    new = _put(reg, "new", parent_model="old", status="active")
    assert reg.get_lineage("new") == [new, old]


# --------------------------------------------------------------------------- #
# prune_old_versions
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("keep, archived", [
    (5, []),
    (3, ["m1", "m2"]),
    (1, ["m1", "m2", "m3", "m4"]),
    (0, ["m1", "m2", "m3", "m4", "m5"]),
])
def test_prune_archives_versions_beyond_keep(reg, keep, archived):
    for v in range(1, 6):
        _put(reg, f"m{v}", version=v, created_at=1000.0 + v, status="trained")
    reg.prune_old_versions("L", keep=keep)
    expected = [f"m{v}" for v in range(1, 6)]
    # list_models is newest-first; compare as sets so this test only asserts
    # which versions were archived (its ordering is pinned separately above).
    assert {m.model_id for m in reg.list_models("L")
            if m.status == "archived"} == set(archived)
    assert {m.model_id for m in reg.list_models("L")
            if m.status == "trained"} == set(expected) - set(archived)


def test_prune_ranks_by_version_not_creation_time(reg):
    # v2 is by far the newest record, but v3 has the highest version: only v3
    # survives keep=1, proving the ranking key is version, not created_at.
    _put(reg, "v2", version=2, created_at=9000.0)
    _put(reg, "v1", version=1, created_at=1.0)
    _put(reg, "v3", version=3, created_at=2.0)
    reg.prune_old_versions("L", keep=1)
    assert reg.get("v1").status == "archived"
    assert reg.get("v2").status == "archived"
    assert reg.get("v3").status == "trained"


def test_prune_keeps_active_and_deployed_even_when_old(reg):
    for v, status in [(1, "active"), (2, "deployed"), (3, "trained"),
                      (4, "trained"), (5, "trained")]:
        _put(reg, f"m{v}", version=v, status=status)
    reg.prune_old_versions("L", keep=1)
    assert reg.get("m1").status == "active"
    assert reg.get("m2").status == "deployed"
    assert reg.get("m3").status == "archived"
    assert reg.get("m4").status == "archived"
    assert reg.get("m5").status == "trained"


def test_prune_is_label_scoped(reg):
    for label in ("A", "B"):
        for v in range(1, 4):
            _put(reg, f"{label}{v}", label=label, version=v)
    reg.prune_old_versions("A", keep=1)
    assert [m.status for m in reg.models.values() if m.label == "A"] == [
        "archived", "archived", "trained",
    ]
    assert all(m.status == "trained" for m in reg.models.values()
               if m.label == "B")


def test_prune_persists_archived_status(reg, tmp_path):
    for v in (1, 2):
        _put(reg, f"m{v}", version=v)
    reg.prune_old_versions("L", keep=1)
    reloaded = ModelRegistry(str(tmp_path / "storage"))
    assert reloaded.get("m1").status == "archived"
    assert reloaded.get("m2").status == "trained"


# --------------------------------------------------------------------------- #
# register
# --------------------------------------------------------------------------- #

def test_register_first_version_and_model_id(reg):
    e = reg.register("combined", "/ckpt", base_model="Qwen/Qwen2.5-7B-Instruct")
    assert e.version == 1
    assert e.model_id == "toolcall-v5-3b-combined-v1"
    assert e.label == "combined"
    assert e.checkpoint_path == "/ckpt"
    assert e.base_model == "Qwen/Qwen2.5-7B-Instruct"
    assert e.status == "trained"
    assert reg.get(e.model_id) is e


def test_register_versions_are_per_label(reg):
    ids = [reg.register(label, "/c").model_id for label in
           ("A", "A", "B", "A")]
    assert ids == [
        "toolcall-v5-3b-A-v1", "toolcall-v5-3b-A-v2",
        "toolcall-v5-3b-B-v1", "toolcall-v5-3b-A-v3",
    ]


def test_register_uses_max_version_plus_one(reg):
    _put(reg, "hand-v7", label="L", version=7)
    e = reg.register("L", "/c")
    assert e.version == 8
    assert e.model_id == "toolcall-v5-3b-L-v8"


def test_register_passes_keyword_fields_into_the_entry(reg):
    e = reg.register("L", "/c", eval_loss=0.3, dataset_size=1200,
                     parent_model="toolcall-v5-3b-L-v1", status="failed")
    assert e.eval_loss == 0.3
    assert e.dataset_size == 1200
    assert e.parent_model == "toolcall-v5-3b-L-v1"
    assert e.status == "failed"


def test_register_rejects_an_unknown_keyword(reg):
    with pytest.raises(TypeError):
        reg.register("L", "/c", not_a_field=1)


def test_register_uses_the_injected_clock(reg, clock):
    first = reg.register("L", "/a")
    second = reg.register("L", "/b")
    assert first.created_at == 1000.0
    assert second.created_at == 1001.0


def test_register_persists_and_reloads(reg, tmp_path):
    e = reg.register("L", "/c", eval_loss=0.4)
    reloaded = ModelRegistry(str(tmp_path / "storage"))
    assert reloaded.get(e.model_id).eval_loss == 0.4
    assert reloaded.get_latest("L").version == 1


# --------------------------------------------------------------------------- #
# CLI main() -- still hermetic: temp dirs + capsys only
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("argv", [
    ["cli", "registry-add"],
    ["cli", "registry-add", "--label=x"],
    ["cli", "registry-add", "--checkpoint=/c"],
])
def test_cli_registry_add_requires_label_and_checkpoint(tmp_path, capsys, argv):
    rc = R.main(_cli_cfg(tmp_path), argv)
    assert rc == 2
    assert ("[error] registry-add requires --label=<name> --checkpoint=<path>"
            in capsys.readouterr().out)


def test_cli_registry_add_persists_with_base(tmp_path, capsys):
    cfg = _cli_cfg(tmp_path)
    rc = R.main(cfg, ["cli", "registry-add", "--label=L", "--checkpoint=/c",
                      "--base=Qwen/Qwen2.5-7B-Instruct"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[registry] registered toolcall-v5-3b-L-v1" in out
    entry = _cli_registry(cfg).get("toolcall-v5-3b-L-v1")
    assert entry.base_model == "Qwen/Qwen2.5-7B-Instruct"


def test_cli_duplicate_flags_use_the_last_occurrence(tmp_path, capsys):
    cfg = _cli_cfg(tmp_path)
    rc = R.main(cfg, ["cli", "registry-add", "--label=first", "--label=second",
                      "--checkpoint=/a", "--checkpoint=/b"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "registered toolcall-v5-3b-second-v1" in out
    entry = _cli_registry(cfg).get("toolcall-v5-3b-second-v1")
    assert entry.checkpoint_path == "/b"


def test_cli_default_command_reports_an_empty_registry(tmp_path, capsys):
    assert R.main(_cli_cfg(tmp_path), ["cli"]) == 0
    assert "[registry] no models registered" in capsys.readouterr().out


def test_cli_list_reports_size_status_and_metrics(tmp_path, capsys):
    cfg = _cli_cfg(tmp_path)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "weights.bin").write_bytes(b"x" * (1024 * 1024))
    registry = _cli_registry(cfg)
    e = registry.register("combined", str(ckpt), eval_loss=0.125,
                          tool_exact_match=0.5)

    assert R.main(cfg, ["cli", "registry-list"]) == 0
    out = capsys.readouterr().out
    assert "[registry] 1 models:" in out
    assert f"{e.model_id} [trained] 1MB loss=0.1250 tool=0.500" in out
    assert f"created={e.created_at} checkpoint={ckpt}" in out


def test_cli_list_filters_by_label(tmp_path, capsys):
    cfg = _cli_cfg(tmp_path)
    registry = _cli_registry(cfg)
    a = registry.register("A", "/a")
    registry.register("B", "/b")
    assert R.main(cfg, ["cli", "registry-list", "--label=A"]) == 0
    out = capsys.readouterr().out
    assert a.model_id in out
    assert "toolcall-v5-3b-B-v1" not in out


def test_cli_unknown_command_prints_help(tmp_path, capsys):
    assert R.main(_cli_cfg(tmp_path), ["cli", "bogus"]) == 0
    out = capsys.readouterr().out
    assert "Commands: registry-list [--label=<name>]" in out
    assert "registry-add --label=<name> --checkpoint=<path>" in out
