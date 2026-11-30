"""Hermetic tests for the pure helpers in ``src.extract_hermes``.

Scope discipline: only deterministic, side-effect-free helpers are exercised
here -- ``_adapt_record``, ``_safe_json``, ``_tool_calls_to_parts`` and
``_safe_neo4j_value``. No SQLite state.db, Neo4j driver, network, credentials,
environment variables, clock or filesystem (not even tmp_path) is touched, so
these tests are safe to run on any runner and deterministic in any order.

I/O-bound functions (``extract_state_db``, ``enrich_from_neo4j``,
``_neo4j_connect``, ``_read_dir``, ``main``) are deliberately out of scope;
the SQLite-backed ones are covered by ``test_extract_hermes_db.py``. Anything
requiring a live Neo4j instance stays uncovered here by design.
"""
from __future__ import annotations

import json

import pytest

from src import extract_hermes as H


# ---------------------------------------------------------------------------
# _adapt_record: normalization of on-disk JSON/JSONL session records
# ---------------------------------------------------------------------------

def test_adapt_record_full_record_preserves_every_field():
    messages = [{"role": "user", "content": "q"}]
    rec = {
        "id": "s1", "title": "Title", "agent": "cli", "source": "ignored",
        "model": "m1", "project_id": "p1", "directory": "/work",
        "time_created": 100, "time_updated": 200, "messages": messages,
    }
    out = H._adapt_record(rec)
    assert out == {
        "source": "hermes",
        "session_id": "s1",
        "title": "Title",
        "agent": "cli",
        "model": "m1",
        "project_id": "p1",
        "directory": "/work",
        "time_created": 100,
        "time_updated": 200,
        "messages": messages,
    }
    assert out["messages"] is messages, "messages must be passed through, not copied"


@pytest.mark.parametrize("fields, expected", [
    ({"id": "primary", "session_id": "secondary"}, "primary"),
    ({"session_id": "secondary"}, "secondary"),
    ({"id": "", "session_id": "fallback"}, "fallback"),
    ({"id": None, "session_id": None}, ""),
    ({}, ""),
])
def test_adapt_record_session_id_fallback(fields, expected):
    out = H._adapt_record(dict(fields, messages=[{"role": "user"}]))
    assert out["session_id"] == expected


@pytest.mark.parametrize("fields, expected", [
    ({"agent": "cli", "source": "cron"}, "cli"),
    ({"source": "cron"}, "cron"),
    ({"agent": "", "source": "cron"}, "cron"),
    ({}, ""),
])
def test_adapt_record_agent_fallback(fields, expected):
    out = H._adapt_record(dict(fields, messages=[{"role": "user"}]))
    assert out["agent"] == expected


def test_adapt_record_normalizes_falsy_optional_fields():
    out = H._adapt_record({
        "id": "s1", "title": None, "agent": None, "source": None,
        "model": None, "project_id": None, "directory": None,
        "time_created": None, "time_updated": None,
        "messages": [{"role": "user"}],
    })
    assert out["source"] == "hermes"
    assert out["title"] == ""
    assert out["agent"] == ""
    assert out["model"] == ""
    assert out["project_id"] == ""
    assert out["directory"] == ""
    assert out["time_created"] == 0
    assert out["time_updated"] == 0


@pytest.mark.parametrize("rec", [
    {},
    {"id": "s1"},
    {"messages": None},
    {"messages": []},
])
def test_adapt_record_returns_none_without_messages(rec):
    assert H._adapt_record(rec) is None


def test_adapt_record_does_not_validate_message_shape():
    """The helper is a schema normalizer, not a validator: odd entries pass."""
    messages = ["not-a-message", None, 3]
    out = H._adapt_record({"id": "s1", "messages": messages})
    assert out["messages"] == messages
    assert out["messages"] is messages


# ---------------------------------------------------------------------------
# _safe_json: JSON decoding with a total (never-raises) contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [{"a": 1}, [1, {"b": 2}], []])
def test_safe_json_returns_containers_verbatim(raw):
    assert H._safe_json(raw) is raw


@pytest.mark.parametrize("text, expected", [
    ('{"a": 1}', {"a": 1}),
    ('[1, "two", null]', [1, "two", None]),
    ('{"nested": {"x": [1, 2]}}', {"nested": {"x": [1, 2]}}),
    ("123", 123),
    ("true", True),
    ('"hello"', "hello"),
    (b'{"a": 1}', {"a": 1}),
])
def test_safe_json_decodes_valid_json(text, expected):
    assert H._safe_json(text) == expected


@pytest.mark.parametrize("raw", [
    None,
    "not json",
    "",
    "{",
    "{'a': 1}",       # single quotes are not valid JSON
    5,                 # json.loads rejects non-string input (TypeError)
    2.5,
    True,
])
def test_safe_json_returns_none_on_decode_failure(raw):
    assert H._safe_json(raw) is None


# ---------------------------------------------------------------------------
# _tool_calls_to_parts: assistant tool_calls -> normalized tool parts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [None, "", "not json", [], {}, 0, False])
def test_tool_calls_to_parts_returns_empty_for_falsy_or_invalid(raw):
    assert H._tool_calls_to_parts(raw) == []


def test_tool_calls_to_parts_part_shape_is_stable():
    parts = H._tool_calls_to_parts([{"id": "c1", "name": "bash", "arguments": {}}])
    assert parts == [{
        "type": "tool",
        "tool": "bash",
        "call_id": "c1",
        "status": "completed",
        "input": {},
        "output": None,
    }]


def test_tool_calls_to_parts_accepts_json_string_input():
    raw = json.dumps([{
        "id": "c1", "name": "bash", "arguments": json.dumps({"cmd": "ls"}),
    }])
    parts = H._tool_calls_to_parts(raw)
    assert len(parts) == 1
    assert parts[0]["tool"] == "bash"
    assert parts[0]["call_id"] == "c1"
    assert parts[0]["input"] == {"cmd": "ls"}


def test_tool_calls_to_parts_accepts_single_dict():
    raw = {"id": "c2", "name": "write", "arguments": {"path": "a.py"}}
    parts = H._tool_calls_to_parts(raw)
    assert len(parts) == 1
    assert parts[0]["tool"] == "write"
    assert parts[0]["input"] is raw["arguments"]


@pytest.mark.parametrize("entry", ["junk", None, 5, [1, 2]])
def test_tool_calls_to_parts_skips_non_dict_entries(entry):
    good = {"id": "c1", "name": "t"}
    parts = H._tool_calls_to_parts([entry, good, entry])
    assert len(parts) == 1
    assert parts[0]["call_id"] == "c1"


def test_tool_calls_to_parts_bare_string_function_is_supported():
    """Regression: calling .get() on a bare string aborted the whole run."""
    parts = H._tool_calls_to_parts([{
        "id": "c1", "function": "terminal", "arguments": '{"cmd":"ls"}',
    }])
    assert parts[0]["tool"] == "terminal"
    assert parts[0]["input"] == {"cmd": "ls"}


@pytest.mark.parametrize("bad_fn", [None, 5, [1, 2], {"unexpected": "shape"}])
def test_tool_calls_to_parts_tolerates_malformed_function_value(bad_fn):
    parts = H._tool_calls_to_parts([{"id": "c1", "name": "t", "function": bad_fn}])
    assert parts[0]["tool"] == "t"


def test_tool_calls_to_parts_function_dict_supplies_name_and_arguments():
    parts = H._tool_calls_to_parts([{
        "function": {"name": "edit", "arguments": '{"file":"a.py"}'},
    }])
    assert parts[0]["tool"] == "edit"
    assert parts[0]["input"] == {"file": "a.py"}
    assert parts[0]["call_id"] is None


def test_tool_calls_to_parts_call_level_fields_win_over_function():
    parts = H._tool_calls_to_parts([{
        "id": "call-id", "name": "call-name", "arguments": {"source": "call"},
        "function": {"name": "fn-name", "arguments": {"source": "fn"}},
    }])
    assert parts[0]["tool"] == "call-name"
    assert parts[0]["input"] == {"source": "call"}


def test_tool_calls_to_parts_call_id_falls_back_to_tool_call_id():
    parts = H._tool_calls_to_parts([{"tool_call_id": "tc-1", "name": "t"}])
    assert parts[0]["call_id"] == "tc-1"


@pytest.mark.parametrize("args, expected", [
    ({"a": 1}, {"a": 1}),                  # already structured
    ('{"a": 1}', {"a": 1}),                # JSON string parses
    ('{not valid json', "{not valid json"),  # regression: keep raw text
    ("", None),                            # empty string is not an argument
    (None, None),
])
def test_tool_calls_to_parts_normalizes_arguments(args, expected):
    parts = H._tool_calls_to_parts([{"name": "t", "arguments": args}])
    assert parts[0]["input"] == expected


def test_tool_calls_to_parts_keeps_multiple_calls_in_order_and_independent():
    raw = [{"id": "a", "name": "one"}, {"id": "b", "name": "two"},
           {"id": "c", "name": "three"}]
    parts = H._tool_calls_to_parts(raw)
    assert [p["tool"] for p in parts] == ["one", "two", "three"]
    parts[0]["output"] = "filled later by the paired tool result"
    assert all(p["output"] is None for p in parts[1:])


# ---------------------------------------------------------------------------
# _safe_neo4j_value: Neo4j -> Python-native value coercion (never raises)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    "text", "", 0, 42, -7, 3.5, True, False,
])
def test_safe_neo4j_value_preserves_python_primitives(value):
    assert H._safe_neo4j_value(value) is value


def test_safe_neo4j_value_stringifies_temporal_and_container_values():
    class FakeTemporal:
        def __str__(self):
            return "2026-01-02T03:04:05+00:00"

    assert H._safe_neo4j_value(FakeTemporal()) == "2026-01-02T03:04:05+00:00"
    assert H._safe_neo4j_value([1, 2]) == "[1, 2]"
    assert H._safe_neo4j_value({"a": 1}) == "{'a': 1}"


def test_safe_neo4j_value_returns_none_for_none():
    assert H._safe_neo4j_value(None) is None


def test_safe_neo4j_value_returns_none_when_stringification_fails():
    class Unprintable:
        def __str__(self):
            raise RuntimeError("cannot render")

    assert H._safe_neo4j_value(Unprintable()) is None
