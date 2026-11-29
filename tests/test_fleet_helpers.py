"""Hermetic tests for src.fleet helpers.

Every test is in-memory or uses pytest's ``tmp_path``; network access is always
monkeypatched and paths are never resolved against the operator's real HOME.
This pins the validation/normalization/dedup contracts of the fleet router
without reading the real endpoints.json or probing a real node.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import fleet as F

# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


def _write_endpoints(tmp_path: Path, data: object) -> str:
    """Write an endpoints payload to tmp_path and return its path."""
    p = tmp_path / "endpoints.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return str(p)


def _fleet_payload() -> dict:
    """A mixed fleet: online/offline, str/dict models, duplicates, trailing '/'."""
    return {
        "nodes": [
            {
                "name": "zeta",
                "online": True,
                "base_url": "http://10.0.0.2:1234/",
                "available_models": ["gpt-oss-20b", "tiny-1b"],
                "loaded_models": [{"id": "qwen-70b"}, "gpt-oss-20b"],
            },
            {
                "name": "alpha",
                "online": True,
                "base_url": "http://10.0.0.1:1234",
                "available_models": ["claude-opus-4"],
                "loaded_models": ["gemma-4-12b"],
            },
            {
                "name": "offline",
                "online": False,
                "base_url": "http://10.0.0.9:1234",
                "available_models": ["qwen-35b"],
                "loaded_models": [],
            },
        ]
    }


class _FlakyPath:
    """Path stand-in that raises OSError for the first ``failures`` reads."""

    def __init__(self, path: str, failures: int):
        self.path = str(path)
        self.failures = failures
        self.attempts = 0

    def exists(self) -> bool:
        return True

    def read_text(self, encoding: str = "utf-8") -> str:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise OSError("transient fleet read failure")
        return '{"nodes": []}'


class _Resp:
    """Minimal context-manager response for the urlopen stand-in."""

    def __init__(self, status: int):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# _validate_path
# ---------------------------------------------------------------------------


def test_validate_path_rejects_empty_and_non_string():
    for bad in ("", None, 0, [], {}):
        with pytest.raises(ValueError, match="non-empty string"):
            F._validate_path(bad)


def test_validate_path_keeps_absolute_paths(tmp_path):
    p = str(tmp_path / "endpoints.json")
    assert F._validate_path(p) == p


def test_validate_path_expands_home_without_touching_real_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert F._validate_path("~/cfg/endpoints.json") == str(
        tmp_path / "cfg" / "endpoints.json"
    )


# ---------------------------------------------------------------------------
# _validate_node
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("node", [
    None,
    "http://node:1234",
    42,
    {},
    {"online": True},                       # missing base_url
    {"online": False, "base_url": "http://n"},  # offline
    {"online": 0, "base_url": "http://n"},      # falsy online
    {"online": True, "base_url": ""},          # empty base_url
    {"online": True, "base_url": None},
    {"online": True, "base_url": 1234},        # non-string base_url
])
def test_validate_node_rejects_bad_entries(node):
    assert F._validate_node(node) is False


def test_validate_node_accepts_minimal_online_node():
    assert F._validate_node({"online": True, "base_url": "http://node:1234"}) is True


# ---------------------------------------------------------------------------
# _normalize_model_name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model, expected", [
    ("  qwen-35b  ", "qwen-35b"),
    ("no-whitespace", "no-whitespace"),
    ("", None),
    ("   \t\n ", None),
    (None, None),
    (35, None),
    ([], None),
    ({}, None),
    ({"name": "  named-12b  "}, "named-12b"),
    ({"id": "id-only-20b"}, "id-only-20b"),
    ({"model": "model-only-70b"}, "model-only-70b"),
    # The `or` chain picks the first *truthy* value, so a whitespace-only or
    # non-string `name` blocks lower-priority keys even though it fails the
    # final `isinstance(str)` check.
    ({"name": "  ", "id": "fallback-id"}, None),
    ({"name": "", "id": "", "model": "  last-32b  "}, "last-32b"),
    ({"name": 123, "id": "numeric-name-skipped"}, None),
    ({"name": [], "id": {}, "model": None}, None),
])
def test_normalize_model_name(model, expected):
    assert F._normalize_model_name(model) == expected


def test_normalize_model_name_prefers_name_then_id_then_model():
    # First *truthy* field wins, matching the production `or` chain.
    assert F._normalize_model_name(
        {"name": "first", "id": "second", "model": "third"}
    ) == "first"
    assert F._normalize_model_name({"id": "second", "model": "third"}) == "second"
    assert F._normalize_model_name({"model": "third"}) == "third"


# ---------------------------------------------------------------------------
# _atomic_read_json / load_fleet
# ---------------------------------------------------------------------------


def test_atomic_read_json_missing_empty_and_invalid(tmp_path):
    missing = str(tmp_path / "missing.json")
    assert F._atomic_read_json(missing) == {}

    empty = tmp_path / "empty.json"
    empty.write_text("  \n\t ", encoding="utf-8")
    assert F._atomic_read_json(str(empty)) == {}

    for bad in ("{not json", "[1, 2, 3]", '"a string"', "null", "42"):
        p = tmp_path / f"bad-{abs(hash(bad))}.json"
        p.write_text(bad, encoding="utf-8")
        assert F._atomic_read_json(str(p)) == {}


def test_atomic_read_json_returns_dict_from_file(tmp_path):
    p = tmp_path / "endpoints.json"
    p.write_text('{"nodes": [], "extra": 7}', encoding="utf-8")
    assert F._atomic_read_json(str(p)) == {"nodes": [], "extra": 7}


def test_atomic_read_json_retries_transient_io_errors(tmp_path, monkeypatch):
    made = []
    sleeps = []

    def factory(path):
        obj = _FlakyPath(path, failures=2)
        made.append(obj)
        return obj

    monkeypatch.setattr(F, "Path", factory)
    monkeypatch.setattr(F.time, "sleep", lambda delay: sleeps.append(delay))

    assert F._atomic_read_json(str(tmp_path / "flaky.json"), retries=3) == {"nodes": []}
    assert made[0].attempts == 3
    assert sleeps == [0.1, 0.2]


def test_atomic_read_json_exhausts_retries_without_crashing(tmp_path, monkeypatch):
    made = []
    sleeps = []

    def factory(path):
        obj = _FlakyPath(path, failures=99)
        made.append(obj)
        return obj

    monkeypatch.setattr(F, "Path", factory)
    monkeypatch.setattr(F.time, "sleep", lambda delay: sleeps.append(delay))

    assert F._atomic_read_json(str(tmp_path / "flaky.json"), retries=3) == {}
    assert made[0].attempts == 3  # 3 tries, then give up
    assert sleeps == [0.1, 0.2]


def test_atomic_read_json_swallows_unexpected_errors(tmp_path, monkeypatch):
    class ExplodingPath:
        def __init__(self, path):
            pass

        def exists(self):
            return True

        def read_text(self, encoding: str = "utf-8") -> str:
            raise RuntimeError("unexpected reader failure")

    monkeypatch.setattr(F, "Path", ExplodingPath)
    assert F._atomic_read_json(str(tmp_path / "boom.json")) == {}


def test_load_fleet_delegates_to_validated_read(tmp_path, monkeypatch):
    data = {"nodes": [{"online": True, "base_url": "http://n"}]}
    ep = _write_endpoints(tmp_path, data)
    assert F.load_fleet(ep) == data

    with pytest.raises(ValueError):
        F.load_fleet("")

    # HOME is monkeypatched, so '~' resolves inside tmp_path.
    monkeypatch.setenv("HOME", str(tmp_path))
    nested = tmp_path / "cfg"
    nested.mkdir()
    (nested / "endpoints.json").write_text(json.dumps(data), encoding="utf-8")
    assert F.load_fleet("~/cfg/endpoints.json") == data


# ---------------------------------------------------------------------------
# list_models
# ---------------------------------------------------------------------------


def test_list_models_filters_sorts_dedups_and_normalizes(tmp_path):
    ep = _write_endpoints(tmp_path, _fleet_payload())
    models = F.list_models(ep, only_large=True)

    assert models == [
        {"node": "alpha", "base_url": "http://10.0.0.1:1234",
         "model": "claude-opus-4"},
        {"node": "alpha", "base_url": "http://10.0.0.1:1234",
         "model": "gemma-4-12b"},
        {"node": "zeta", "base_url": "http://10.0.0.2:1234",
         "model": "gpt-oss-20b"},
        {"node": "zeta", "base_url": "http://10.0.0.2:1234",
         "model": "qwen-70b"},
    ]
    # offline node excluded; duplicate (base_url, model) appears once
    assert all(m["node"] != "offline" for m in models)
    assert sum(m["model"] == "gpt-oss-20b" for m in models) == 1
    # trailing slash stripped from every base_url
    assert all(not m["base_url"].endswith("/") for m in models)


def test_list_models_only_large_false_keeps_small_models(tmp_path):
    ep = _write_endpoints(tmp_path, _fleet_payload())
    models = F.list_models(ep, only_large=False)
    assert [m["model"] for m in models] == [
        "claude-opus-4", "gemma-4-12b", "gpt-oss-20b", "qwen-70b", "tiny-1b",
    ]


def test_list_models_skips_malformed_nodes(tmp_path):
    data = {
        "nodes": [
            "not a node",
            None,
            {"name": "no-online", "base_url": "http://n"},
            {"name": "offline", "online": False, "base_url": "http://n",
             "available_models": ["qwen-35b"]},
            {"name": "empty-base", "online": True, "base_url": ""},
            {"name": "good", "online": True, "base_url": "http://good",
             "available_models": ["gpt-oss-20b"]},
        ]
    }
    models = F.list_models(_write_endpoints(tmp_path, data))
    assert models == [{"node": "good", "base_url": "http://good",
                       "model": "gpt-oss-20b"}]


def test_list_models_ignores_non_list_model_sources_and_bad_models(tmp_path):
    data = {
        "nodes": [{
            "name": "odd",
            "online": True,
            "base_url": "http://odd",
            "available_models": "gpt-oss-20b",   # str, not list -> ignored
            "loaded_models": [None, 42, "  ", {"model": "  opus-4  "}],
        }]
    }
    models = F.list_models(_write_endpoints(tmp_path, data))
    assert models == [{"node": "odd", "base_url": "http://odd",
                       "model": "opus-4"}]


def test_list_models_node_name_fallback_and_missing_nodes(tmp_path):
    data = {
        "nodes": [
            {"online": True, "base_url": "http://a",
             "available_models": ["qwen-35b"]},
            {"name": "   ", "online": True, "base_url": "http://b",
             "available_models": ["qwen-35b"]},
        ]
    }
    # Distinct base_urls mean distinct dedup keys, so both rows survive;
    # missing/blank node names fall back to "?".
    models = F.list_models(_write_endpoints(tmp_path, data))
    assert {m["base_url"] for m in models} == {"http://a", "http://b"}
    assert all(m["node"] == "?" for m in models)

    for bad in ({}, {"nodes": None}, {"nodes": "gpt-oss-20b"}):
        assert F.list_models(_write_endpoints(tmp_path, bad)) == []


# ---------------------------------------------------------------------------
# pick_model
# ---------------------------------------------------------------------------


def test_pick_model_hint_matching_is_case_insensitive_and_stripped(tmp_path):
    ep = _write_endpoints(tmp_path, _fleet_payload())
    assert F.pick_model("gemma", ep)["model"] == "gemma-4-12b"
    assert F.pick_model("  QWEN  ", ep)["model"] == "qwen-70b"
    assert F.pick_model("OPUS", ep)["model"] == "claude-opus-4"


def test_pick_model_unmatched_hint_returns_none(tmp_path):
    ep = _write_endpoints(tmp_path, _fleet_payload())
    assert F.pick_model("does-not-exist", ep) is None


def test_pick_model_without_usable_hint_returns_first_sorted(tmp_path):
    ep = _write_endpoints(tmp_path, _fleet_payload())
    first = F.list_models(ep)[0]
    for hint in (None, "", "   ", 123):
        assert F.pick_model(hint, ep) == first


def test_pick_model_with_empty_fleet_returns_none(tmp_path):
    ep = _write_endpoints(tmp_path, {"nodes": []})
    assert F.pick_model(None, ep) is None
    assert F.pick_model("anything", ep) is None


# ---------------------------------------------------------------------------
# probe_health / filter_healthy (network always monkeypatched)
# ---------------------------------------------------------------------------


def test_probe_health_rejects_bad_urls_without_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("urlopen must not be called")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    for bad in ("", None, 42, []):
        assert F.probe_health(bad) is False


def test_probe_health_builds_url_and_checks_status(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout):
        calls.append((req.full_url, req.get_method(), timeout))
        return _Resp(200)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert F.probe_health("http://node:1234/", timeout=1.5) is True
    assert calls == [("http://node:1234/v1/models", "GET", 1.5)]


def test_probe_health_non_200_and_exceptions_are_false(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(503))
    assert F.probe_health("http://node:1234") is False

    def boom(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    assert F.probe_health("http://node:1234") is False


def test_filter_healthy_skips_bad_entries_and_keeps_order(monkeypatch):
    seen = []

    def fake_probe(base, timeout):
        seen.append((base, timeout))
        return base == "http://good"

    monkeypatch.setattr(F, "probe_health", fake_probe)
    models = [
        {"base_url": "http://good", "model": "a"},
        "not a dict",
        {"model": "no-base"},
        {"base_url": "", "model": "empty-base"},
        {"base_url": "http://bad", "model": "b"},
        {"base_url": "http://good", "model": "c"},
    ]
    assert F.filter_healthy(models, timeout=0.5) == [models[0], models[5]]
    assert seen == [
        ("http://good", 0.5), ("http://bad", 0.5), ("http://good", 0.5),
    ]


def test_filter_healthy_non_list_returns_empty(monkeypatch):
    monkeypatch.setattr(F, "probe_health", lambda *a, **k: True)
    for bad in (None, {}, "http://node"):
        assert F.filter_healthy(bad) == []
