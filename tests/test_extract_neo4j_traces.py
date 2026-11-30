"""Hermetic tests for src.extract_neo4j_traces pure-logic helpers.

No Neo4j server, network access, or ambient operator configuration is needed:
config is built in memory, environment overrides are controlled with
monkeypatch, and watermark files live under pytest's tmp_path.
"""
from __future__ import annotations

import json
import os

import pytest

from src import extract_neo4j_traces as T
from src.config import Config

# Every environment variable _get_neo4j_config consults. Tests clear or pin
# these explicitly so resolution never depends on the machine running pytest.
_NEO_ENV = (
    "NEO4J_TRACES_URI",
    "NEO4J_TRACES_DB",
    "NEO4J_TRACES_USER",
    "NEO4J_TRACES_PASSWORD",
    "NEO4J_PASSWORD",
)


@pytest.fixture
def clean_neo_env(monkeypatch):
    """Remove all Neo4j env overrides, returning monkeypatch for callers."""
    for name in _NEO_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _cfg_with_raw_dir(tmp_path, neo=None):
    """Config whose raw_dir points at an isolated temp directory."""
    raw = {"paths": {"raw_dir": str(tmp_path)}}
    if neo is not None:
        raw["sources"] = {"neo4j_traces": neo}
    return Config(raw=raw)


# ---------------------------------------------------------------------------
# Watermark helpers (filesystem access confined to tmp_path)
# ---------------------------------------------------------------------------

def test_watermark_path_uses_raw_dir(tmp_path):
    cfg = _cfg_with_raw_dir(tmp_path)
    expected = os.path.join(str(tmp_path), "neo4j-traces-watermark.json")
    assert T._watermark_path(cfg) == expected


def test_read_watermark_missing_file_defaults(tmp_path):
    cfg = _cfg_with_raw_dir(tmp_path)
    assert T._read_watermark(cfg) == {
        "trace_groups": 0, "tool_calls": 0, "last_ts": None}


def test_read_watermark_malformed_json_defaults(tmp_path):
    cfg = _cfg_with_raw_dir(tmp_path)
    (tmp_path / "neo4j-traces-watermark.json").write_text("{not json")
    assert T._read_watermark(cfg) == {
        "trace_groups": 0, "tool_calls": 0, "last_ts": None}


def test_write_read_watermark_roundtrip(tmp_path):
    cfg = _cfg_with_raw_dir(tmp_path)
    wm = {"trace_groups": 7, "tool_calls": 3, "last_ts": 123.5}
    T._write_watermark(cfg, wm)
    assert T._read_watermark(cfg) == wm


def test_write_watermark_swallows_write_errors(tmp_path, monkeypatch):
    cfg = _cfg_with_raw_dir(tmp_path)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(T, "atomic_write_json", boom)
    T._write_watermark(cfg, {"trace_groups": 1})  # must not propagate


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------

def test_get_neo4j_config_defaults(clean_neo_env):
    neo = T._get_neo4j_config(Config(raw={}))
    assert neo == {
        "uri": T.DEFAULT_NEO4J_URI,
        "database": "assistx",
        "user": "neo4j",
        "password": None,
    }


def test_get_neo4j_config_from_env(clean_neo_env, monkeypatch):
    monkeypatch.setenv("NEO4J_TRACES_URI", "bolt://env-host:7687")
    monkeypatch.setenv("NEO4J_TRACES_DB", "env-db")
    monkeypatch.setenv("NEO4J_TRACES_USER", "env-user")
    monkeypatch.setenv("NEO4J_TRACES_PASSWORD", "test-pw")
    neo = T._get_neo4j_config(Config(raw={}))
    assert neo == {
        "uri": "bolt://env-host:7687",
        "database": "env-db",
        "user": "env-user",
        "password": "test-pw",
    }


def test_get_neo4j_config_from_config(clean_neo_env):
    cfg = Config(raw={"sources": {"neo4j_traces": {
        "uri": "bolt://cfg-host:7687", "database": "cfg-db",
        "user": "cfg-user", "password": "cfg-pw"}}})
    assert T._get_neo4j_config(cfg) == {
        "uri": "bolt://cfg-host:7687",
        "database": "cfg-db",
        "user": "cfg-user",
        "password": "cfg-pw",
    }


def test_get_neo4j_config_config_beats_env_for_uri_db_user(clean_neo_env, monkeypatch):
    monkeypatch.setenv("NEO4J_TRACES_URI", "bolt://env-host:7687")
    monkeypatch.setenv("NEO4J_TRACES_DB", "env-db")
    monkeypatch.setenv("NEO4J_TRACES_USER", "env-user")
    cfg = Config(raw={"sources": {"neo4j_traces": {
        "uri": "bolt://cfg-host", "database": "cfg-db", "user": "cfg-user"}}})
    neo = T._get_neo4j_config(cfg)
    assert neo["uri"] == "bolt://cfg-host"
    assert neo["database"] == "cfg-db"
    assert neo["user"] == "cfg-user"


def test_get_neo4j_config_password_precedence(clean_neo_env, monkeypatch):
    cfg = Config(raw={"sources": {"neo4j_traces": {"password": "cfg-pw"}}})
    assert T._get_neo4j_config(cfg)["password"] == "cfg-pw"

    monkeypatch.setenv("NEO4J_PASSWORD", "legacy-pw")
    assert T._get_neo4j_config(cfg)["password"] == "legacy-pw"

    monkeypatch.setenv("NEO4J_TRACES_PASSWORD", "traces-pw")
    assert T._get_neo4j_config(cfg)["password"] == "traces-pw"


def test_get_neo4j_config_null_section_is_empty(clean_neo_env):
    cfg = Config(raw={"sources": {"neo4j_traces": None}})
    assert T._get_neo4j_config(cfg) == {
        "uri": T.DEFAULT_NEO4J_URI,
        "database": T.DEFAULT_NEO4J_DB,
        "user": T.DEFAULT_NEO4J_USER,
        "password": None,
    }


# ---------------------------------------------------------------------------
# Value coercion helpers
# ---------------------------------------------------------------------------

def test_safe_json_variants():
    assert T._safe_json(None) is None
    assert T._safe_json('{"a": 1}') == {"a": 1}
    assert T._safe_json("not json") == "not json"
    payload = {"already": "dict"}
    assert T._safe_json(payload) is payload


def test_safe_json_lists_and_scalar_strings():
    payload = [1, 2, 3]
    assert T._safe_json(payload) is payload
    assert T._safe_json("[1, 2]") == [1, 2]
    assert T._safe_json("42") == 42
    assert T._safe_json("true") is True


def test_safe_str_variants():
    assert T._safe_str(None) == ""
    assert T._safe_str(None, default="n/a") == "n/a"
    assert T._safe_str("hello") == "hello"
    assert T._safe_str(123) == "123"

    class Wrapped:
        def __str__(self):
            return "wrapped"

    assert T._safe_str(Wrapped()) == "wrapped"

    class Broken:
        def __str__(self):
            raise RuntimeError("boom")

    assert T._safe_str(Broken()) == ""
    assert T._safe_str(Broken(), default="fallback") == "fallback"


def test_safe_neo4j_value_primitives():
    assert T._safe_neo4j_value(None) is None
    assert T._safe_neo4j_value("hello") == "hello"
    assert T._safe_neo4j_value(42) == 42
    assert T._safe_neo4j_value(True) is True
    assert T._safe_neo4j_value([1, 2, 3]) == [1, 2, 3]
    assert T._safe_neo4j_value({"a": 1}) == {"a": 1}


@pytest.mark.parametrize("type_name", [
    "DateTime", "Date", "Time", "LocalDateTime",
    "LocalTime", "Duration", "OffsetTime",
])
def test_safe_neo4j_value_temporal_types(type_name):
    obj = type(type_name, (), {"__str__": lambda self: "TS"})()
    assert T._safe_neo4j_value(obj) == "TS"


def test_safe_neo4j_value_recurses_into_containers():
    temporal = type("DateTime", (), {"__str__": lambda self: "TS"})()
    assert T._safe_neo4j_value((1, temporal)) == [1, "TS"]
    assert T._safe_neo4j_value({"a": [temporal, {"b": temporal}]}) == {
        "a": ["TS", {"b": "TS"}]}


def test_safe_neo4j_value_mapping_like_object():
    mapping = type("MapLike", (), {
        "items": lambda self: [("a", 1), ("b", 2)]})()
    assert T._safe_neo4j_value(mapping) == {"a": 1, "b": 2}


def test_safe_neo4j_value_items_failure_falls_back_to_str():
    class Weird:
        def items(self):
            raise RuntimeError("no items here")

        def __str__(self):
            return "weird-str"

    assert T._safe_neo4j_value(Weird()) == "weird-str"


def test_safe_neo4j_value_str_failure_returns_none():
    class Broken:
        def __str__(self):
            raise RuntimeError("boom")

    assert T._safe_neo4j_value(Broken()) is None


# ---------------------------------------------------------------------------
# Trace group -> session conversion
# ---------------------------------------------------------------------------

def test_trace_group_to_session_basic():
    group = {"correlation_id": "abc-123", "current_state": "completed"}
    events = [
        {"event_id": "e1", "event_type": "router.route_decision", "source": "auto-router",
         "payload_json": '{"candidates": [{"model": "qwen3.5-2b"}]}', "ts": "2026-08-24T00:00:00Z"},
        {"event_id": "e2", "event_type": "router.execution_stage.completed", "source": "auto-router",
         "payload_json": '{"status": "ok"}', "ts": "2026-08-24T00:00:01Z"},
    ]
    rec = T._trace_group_to_session(group, events)
    assert rec is not None
    assert rec["source"] == "neo4j-traces"
    assert rec["session_id"] == "trace_abc-123"
    assert len(rec["messages"]) == 2


def test_trace_group_to_session_full_record_shape():
    group = {"correlation_id": "abcdefghijklmnop", "current_state": "completed"}
    events = [
        {"event_id": "e1", "event_type": "router.decision", "source": "auto-router",
         "payload_json": '{"selected_model": "qwen", "status": "ok"}',
         "ts": "t1", "created_at": "c1"},
        {"event_id": "e2", "event_type": "tool.use", "source": "some-user",
         "payload_json": '{"candidates": ["a", "b"]}',
         "ts": "t2", "created_at": "c2"},
    ]
    assert T._trace_group_to_session(group, events) == {
        "source": "neo4j-traces",
        "session_id": "trace_abcdefghijklmnop",
        "title": "Trace abcdefghijkl",
        "agent": "neo4j-traces",
        "model": "",
        "project_id": "",
        "directory": "",
        "time_created": "t1",
        "time_updated": "t2",
        "messages": [
            {"id": "e1", "role": "assistant", "agent": "auto-router", "model": "",
             "time": "t1",
             "parts": [{"type": "text",
                        "text": "[router.decision] selected_model=qwen | status=ok"}]},
            {"id": "e2", "role": "user", "agent": "some-user", "model": "",
             "time": "t2",
             "parts": [{"type": "text", "text": '[tool.use] candidates=["a", "b"]'}]},
        ],
    }


@pytest.mark.parametrize("source", ["auto-router", "auto-assign", "auto-assist"])
def test_trace_group_to_session_assistant_sources(source):
    events = [
        {"event_id": "e1", "event_type": "a", "source": source, "payload_json": "{}", "ts": "t1"},
        {"event_id": "e2", "event_type": "b", "source": "human", "payload_json": "{}", "ts": "t2"},
    ]
    rec = T._trace_group_to_session({"correlation_id": "cid"}, events)
    assert rec["messages"][0]["role"] == "assistant"
    assert rec["messages"][1]["role"] == "user"


def test_trace_group_to_session_ts_fallback_and_plain_payloads():
    events = [
        {"event_id": "e1", "event_type": "a", "source": "s",
         "payload_json": "{}", "created_at": "c1"},
        {"event_id": "e2", "event_type": "b", "source": "s",
         "payload_json": None, "created_at": "c2"},
        {"event_id": "e3", "event_type": "c", "source": "s",
         "payload_json": "plain text", "ts": "t3"},
    ]
    rec = T._trace_group_to_session({"correlation_id": "cid"}, events)
    msgs = rec["messages"]
    assert [m["time"] for m in msgs] == ["c1", "c2", "t3"]
    assert msgs[0]["parts"][0]["text"] == "[a] {}"
    assert msgs[1]["parts"][0]["text"] == "[b] None"
    assert msgs[2]["parts"][0]["text"] == "[c] plain text"
    # ts key is absent in the first event -> _safe_str(0) == "0";
    # the last event has ts="t3" -> time_updated uses it.
    assert rec["time_created"] == "0"
    assert rec["time_updated"] == "t3"


def test_trace_group_to_session_truncates_large_payload_summaries():
    big = ["x" * 600]
    events = [
        {"event_id": "e1", "event_type": "a", "source": "s",
         "payload_json": json.dumps({"candidates": big}), "ts": "t1"},
        {"event_id": "e2", "event_type": "b", "source": "s",
         "payload_json": json.dumps({"unrelated": big}), "ts": "t2"},
    ]
    rec = T._trace_group_to_session({"correlation_id": "cid"}, events)
    first = rec["messages"][0]["parts"][0]["text"]
    second = rec["messages"][1]["parts"][0]["text"]
    assert first.startswith("[a] candidates=")
    assert len(first) == len("[a] candidates=") + 500
    assert second.startswith("[b] {")
    assert len(second) == len("[b] ") + 500


def test_trace_group_to_session_too_few_events():
    group = {"correlation_id": "abc-123"}
    events = [{"event_id": "e1", "event_type": "test", "source": "s",
               "payload_json": "{}", "ts": "t1"}]
    assert T._trace_group_to_session(group, events) is None
    assert T._trace_group_to_session(group, []) is None


def test_trace_group_to_session_no_corr_id():
    group = {"correlation_id": ""}
    events = [{"event_id": "e1", "event_type": "test", "source": "s",
               "payload_json": "{}", "ts": "t1"},
              {"event_id": "e2", "event_type": "test2", "source": "s",
               "payload_json": "{}", "ts": "t2"}]
    assert T._trace_group_to_session(group, events) is None
    assert T._trace_group_to_session({}, events) is None


# ---------------------------------------------------------------------------
# Tool call -> session conversion
# ---------------------------------------------------------------------------

def test_tool_call_to_session_full_record_shape():
    tc = {
        "id": "tc-1", "tool": "bash", "ok": True,
        "input_json": '{"command": "ls"}',
        "output_json": '{"out": "ok"}',
        "run_id": "run-9",
        "started_at": "t-start", "ended_at": "t-end",
    }
    assert T._tool_call_to_session(tc) == {
        "source": "neo4j-traces",
        "session_id": "toolcall_tc-1",
        "title": "Tool: bash",
        "agent": "neo4j-traces",
        "model": "",
        "project_id": "",
        "directory": "",
        "time_created": "t-start",
        "time_updated": "t-end",
        "messages": [
            {"id": "tc_tc-1_user", "role": "user", "agent": "neo4j-traces", "model": "",
             "time": "t-start", "parts": [{"type": "text", "text": "Use the bash tool."}]},
            {"id": "tc_tc-1_assistant", "role": "assistant", "agent": "neo4j-traces",
             "model": "", "time": "t-start", "parts": [
                 {"type": "tool", "tool": "bash", "call_id": "tc-1",
                  "status": "completed", "input": {"command": "ls"},
                  "output": {"out": "ok"}}]},
        ],
    }


def test_tool_call_to_session_failed_call_with_invalid_json():
    tc = {"id": 7, "tool": "edit", "ok": False, "input_json": "not json",
          "output_json": None, "started_at": None, "ended_at": 123}
    rec = T._tool_call_to_session(tc)
    assert rec["session_id"] == "toolcall_7"
    assert rec["title"] == "Tool: edit"
    assert rec["time_created"] == ""
    assert rec["time_updated"] == "123"
    msgs = rec["messages"]
    assert msgs[0]["id"] == "tc_7_user"
    assert msgs[0]["time"] is None  # message time uses raw value, not _safe_str
    assert msgs[1]["id"] == "tc_7_assistant"
    part = msgs[1]["parts"][0]
    assert part == {"type": "tool", "tool": "edit", "call_id": 7,
                    "status": "failed", "input": "not json", "output": None}


def test_tool_call_to_session_requires_tool():
    assert T._tool_call_to_session({}) is None
    assert T._tool_call_to_session({"tool": ""}) is None
