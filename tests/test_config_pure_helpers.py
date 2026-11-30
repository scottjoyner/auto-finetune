"""Hermetic tests for src.config's pure helpers: ``Config.get`` / ``Config.path``.

Nothing here reads config.yaml, inspects the real checkout layout, or writes to
the filesystem. ``project_root()`` is patched to a synthetic constant, so every
path assertion depends only on the mapping passed into ``Config``. The tests
use only pytest + the stdlib and would behave identically on any machine.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src import config as C
from src.config import Config

ROOT = os.path.join(os.sep, "hermetic", "project-root")
ABS = os.path.join(os.sep, "hermetic", "absolute")


@pytest.fixture(autouse=True)
def _pinned_project_root(monkeypatch):
    """Keep path resolution away from the real repository location."""
    monkeypatch.setattr(C, "project_root", lambda: ROOT)


# --- Config.get --------------------------------------------------------------

def test_get_with_no_keys_returns_the_raw_mapping_itself():
    raw = {"a": 1}
    assert Config(raw=raw).get() is raw


def test_get_single_and_nested_keys():
    cfg = Config(raw={"top": 1, "a": {"b": {"c": 7}}})
    assert cfg.get("top") == 1
    assert cfg.get("a", "b") == {"c": 7}
    assert cfg.get("a", "b", "c") == 7


@pytest.mark.parametrize("keys", [
    ("missing",),
    ("a", "missing"),
    ("a", "b", "missing"),
    ("missing", "b", "c"),
])
def test_get_missing_key_returns_default(keys):
    cfg = Config(raw={"a": {"b": {"c": 7}}})
    assert cfg.get(*keys, default="sentinel") == "sentinel"


def test_get_missing_key_defaults_to_none():
    cfg = Config(raw={"a": 1})
    assert cfg.get("b") is None
    assert cfg.get("a", "b") is None


@pytest.mark.parametrize("value", [0, 1, "", "text", [1, 2], (1,), None, True])
def test_get_stops_at_non_dict_intermediate_node(value):
    """Traversal stops (and falls back) when a parent is not a mapping."""
    cfg = Config(raw={"a": value})
    assert cfg.get("a", "child", default="sentinel") == "sentinel"


@pytest.mark.parametrize("value", [0, False, "", [], {}, None])
def test_get_returns_present_falsy_value_instead_of_default(value):
    """Presence is decided by `k in node`, not by the value's truthiness."""
    cfg = Config(raw={"key": value})
    assert cfg.get("key", default="sentinel") == value


def test_get_accepts_non_string_keys():
    cfg = Config(raw={1: {("a", "b"): "value"}})
    assert cfg.get(1, ("a", "b")) == "value"


def test_get_on_non_mapping_raw_returns_default():
    cfg = Config(raw=None)
    assert cfg.get() is None
    assert cfg.get("a", default="sentinel") == "sentinel"


def test_get_does_not_mutate_raw():
    raw = {"a": {"b": 1}}
    cfg = Config(raw=raw)
    assert cfg.get("a", "b") == 1
    assert cfg.get("missing", default=[]) == []
    assert raw == {"a": {"b": 1}}


# --- Config.path / Config.paths ----------------------------------------------

def test_path_falls_back_to_root_data_name():
    cfg = Config(raw={})
    assert cfg.path("raw_dir") == os.path.join(ROOT, "data", "raw_dir")


@pytest.mark.parametrize("paths", [{}, None, "", 0, {"other": "data/other"}])
def test_path_fallback_when_name_not_configured(paths):
    cfg = Config(raw={"paths": paths})
    assert cfg.path("missing") == os.path.join(ROOT, "data", "missing")


@pytest.mark.parametrize("name, tail", [
    ("logs", ("data", "logs")),
    (os.path.join("nested", "deep"), ("data", "nested", "deep")),
    ("", ("data", "")),
])
def test_path_fallback_joins_root_data_and_name(name, tail):
    assert Config(raw={}).path(name) == os.path.join(ROOT, *tail)


def test_path_uses_configured_relative_path_under_pinned_root():
    cfg = Config(raw={"paths": {"raw_dir": os.path.join("data", "raw")}})
    assert cfg.path("raw_dir") == os.path.join(ROOT, "data", "raw")


def test_path_passes_through_absolute_configured_path():
    cfg = Config(raw={"paths": {"raw_dir": ABS}})
    assert cfg.path("raw_dir") == ABS


def test_path_accepts_pathlike_configured_value():
    cfg = Config(raw={"paths": {"raw_dir": Path(ABS)}})
    # An absolute pathlike is returned as-is by os.path.join, so compare the
    # filesystem representation rather than asserting a str instance.
    assert os.fspath(cfg.path("raw_dir")) == ABS


def test_paths_resolves_every_entry_with_pinned_root():
    cfg = Config(raw={"paths": {"raw": "data/raw", "abs": ABS}})
    assert cfg.paths == {
        "raw": os.path.join(ROOT, "data", "raw"),
        "abs": ABS,
    }


@pytest.mark.parametrize("falsy", [{}, None, "", 0])
def test_paths_treats_falsy_paths_value_as_empty(falsy):
    assert Config(raw={"paths": falsy}).paths == {}


def test_path_reads_raw_each_time_without_caching():
    cfg = Config(raw={})
    before = cfg.path("raw_dir")
    cfg.raw["paths"] = {"raw_dir": ABS}
    assert before == os.path.join(ROOT, "data", "raw_dir")
    assert cfg.path("raw_dir") == ABS


def test_path_and_paths_do_not_create_directories(tmp_path, monkeypatch):
    """Resolution must be pure; only ensure_dirs() is allowed to write."""
    root = str(tmp_path / "root")
    monkeypatch.setattr(C, "project_root", lambda: root)
    cfg = Config(raw={"paths": {"raw_dir": "data/raw"}})
    resolved = cfg.path("raw_dir")
    fallback = cfg.path("never-configured")
    _ = cfg.paths
    assert not os.path.exists(root)
    assert not os.path.exists(resolved)
    assert not os.path.exists(fallback)
