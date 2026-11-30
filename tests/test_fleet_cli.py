"""Hermetic tests for the src.fleet main CLI.

No real endpoints.json, LAN probe, credential, or model load is used: every
test supplies a tmp_path endpoints file, and an autouse fixture forbids the
network probe unless a test explicitly replaces it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import fleet as F

REAL_PROBE = F.probe_health


class _FakeResponse:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


ENDPOINTS = {
    "nodes": [
        {"name": "big", "online": True, "base_url": "http://10.0.0.1:1234/",
         "available_models": ["qwen3.6-35b-a3b-claude-opus", "tiny-1b"],
         "loaded_models": []},
        {"name": "offline", "online": False, "base_url": "http://10.0.0.2:1234",
         "available_models": ["gpt-oss-20b"], "loaded_models": []},
        {"name": "mid", "online": True, "base_url": "http://10.0.0.3:1234",
         "available_models": [], "loaded_models": [
             {"name": "gemma-4-12b"}]},
    ]
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any accidental real health probe fails the test loudly."""
    def forbidden(*args, **kwargs):
        raise AssertionError("fleet CLI tests must not perform network I/O")

    monkeypatch.setattr(F, "probe_health", forbidden)


@pytest.fixture
def endpoints(tmp_path: Path) -> str:
    path = tmp_path / "endpoints.json"
    path.write_text(json.dumps(ENDPOINTS), encoding="utf-8")
    return str(path)


def test_no_command_prints_help_and_returns_2(capsys):
    assert F.main([]) == 2
    out = capsys.readouterr().out
    assert "usage: fleet" in out
    assert "{list,pick,health}" in out


def test_help_flag_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        F.main(["--help"])
    assert exc.value.code == 0
    assert "Read-only lan fleet-router helper" in capsys.readouterr().out


def test_list_json_is_deterministic_and_read_only(endpoints, capsys):
    assert F.main(["list", "--endpoints", endpoints, "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows == [
        {"node": "big", "base_url": "http://10.0.0.1:1234",
         "model": "qwen3.6-35b-a3b-claude-opus"},
        {"node": "mid", "base_url": "http://10.0.0.3:1234",
         "model": "gemma-4-12b"},
    ]


def test_list_tsv_includes_node_url_model_only(endpoints, capsys):
    assert F.main(["list", "--endpoints", endpoints]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "big\thttp://10.0.0.1:1234\tqwen3.6-35b-a3b-claude-opus",
        "mid\thttp://10.0.0.3:1234\tgemma-4-12b",
    ]


def test_list_all_includes_small_and_loaded_models(endpoints, capsys):
    assert F.main(["list", "--endpoints", endpoints, "--all", "--json"]) == 0
    models = [r["model"] for r in json.loads(capsys.readouterr().out)]
    # Offline nodes are excluded even with --all; rows sort by (node, model).
    assert models == ["qwen3.6-35b-a3b-claude-opus", "tiny-1b", "gemma-4-12b"]


def test_list_healthy_filters_via_patched_probe(monkeypatch, endpoints, capsys):
    seen = []

    def fake_probe(base_url, timeout):
        seen.append((base_url, timeout))
        return base_url.endswith("0.1:1234")

    monkeypatch.setattr(F, "probe_health", fake_probe)
    assert F.main(["list", "--endpoints", endpoints, "--healthy",
                   "--timeout=2.5", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["model"] for r in rows] == ["qwen3.6-35b-a3b-claude-opus"]
    # Normalized (trailing-slash-stripped) URLs are probed with the given timeout.
    assert seen == [("http://10.0.0.1:1234", 2.5),
                    ("http://10.0.0.3:1234", 2.5)]


def test_pick_hint_hit_and_miss(endpoints, capsys):
    assert F.main(["pick", "--endpoints", endpoints, "--hint=gemma"]) == 0
    assert capsys.readouterr().out.strip() == "gemma-4-12b"

    assert F.main(["pick", "--endpoints", endpoints, "--hint=nope", "--json"]) == 1
    assert capsys.readouterr().out.strip() == "null"


def test_pick_default_is_first_sorted_model(endpoints, capsys):
    assert F.main(["pick", "--endpoints", endpoints, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "node": "big", "base_url": "http://10.0.0.1:1234",
        "model": "qwen3.6-35b-a3b-claude-opus",
    }


def test_health_subcommand_delegates_to_probe(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(F, "probe_health",
                        lambda url, timeout: seen.append((url, timeout)) or False)
    assert F.main(["health", "http://node:8000/", "--timeout=0.25"]) == 1
    assert seen == [("http://node:8000/", 0.25)]
    assert capsys.readouterr().out.strip() == "unhealthy"


def test_health_subcommand_success_returns_zero(monkeypatch, capsys):
    monkeypatch.setattr(F, "probe_health", lambda url, timeout: True)
    assert F.main(["health", "http://node:8000"]) == 0
    assert capsys.readouterr().out.strip() == "healthy"


def test_missing_or_corrupt_endpoints_file_is_empty(tmp_path, capsys):
    missing = str(tmp_path / "absent.json")
    assert F.main(["list", "--endpoints", missing, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    corrupt = tmp_path / "bad.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert F.main(["pick", "--endpoints", str(corrupt)]) == 1
    assert capsys.readouterr().out == ""


def test_unknown_command_is_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        F.main(["bogus"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_probe_health_uses_v1_models_url_without_real_network(monkeypatch):
    import urllib.request

    monkeypatch.setattr(F, "probe_health", REAL_PROBE)
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["method"] = req.get_method()
        seen["timeout"] = timeout
        return _FakeResponse(200)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert F.probe_health("http://node:8000/", 1.5) is True
    assert seen == {"url": "http://node:8000/v1/models",
                    "method": "GET", "timeout": 1.5}

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout: _FakeResponse(500))
    assert F.probe_health("http://node:8000") is False

    def refuse(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert F.probe_health("http://node:8000") is False
    assert F.probe_health("") is False


def test_filter_healthy_ignores_malformed_entries(monkeypatch):
    monkeypatch.setattr(F, "probe_health", lambda url, timeout: True)
    assert F.filter_healthy("not-a-list") == []
    assert F.filter_healthy([None, {}, {"base_url": "http://ok"}]) == [
        {"base_url": "http://ok"}]
