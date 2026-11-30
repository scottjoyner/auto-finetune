"""Hermetic tests for the pure helpers in src.repair_mix.

``_asst_call`` and ``_normalize_prompt`` are pure transformations: the tests
below pin their exact output shapes, fail-fast behaviour, determinism and
no-mutation contract. When ``to_hermes`` is involved it is either mocked (to
prove delegation and the ``system=""`` argument) or called for real -- it is
itself pure, so no model, database, network or GPU is needed. The file-backed
helpers are exercised only through ``tmp_path`` fixtures, so nothing escapes
the test's temporary directory.
"""
from __future__ import annotations

import copy
import json
from unittest.mock import patch

import pytest

from src import repair_mix
from src.repair_mix import (
    _asst_call,
    _normalize_prompt,
    build_dpo_mix,
    iter_messages_mix,
    validate_messages_mix,
)


# --- _asst_call -------------------------------------------------------------

def test_asst_call_exact_shape():
    """A repair call becomes one OpenAI-style assistant tool-call message."""
    out = _asst_call({"name": "write_file",
                      "arguments": {"path": "x.py", "content": "good"}})
    assert out == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": "x.py", "content": "good"}),
            },
        }],
    }


def test_asst_call_arguments_default_to_empty_object():
    fn = _asst_call({"name": "noop"})["tool_calls"][0]["function"]
    assert fn["arguments"] == "{}"
    assert json.loads(fn["arguments"]) == {}


@pytest.mark.parametrize("arguments", [
    {"n": 1, "flag": True, "none": None, "items": ["a", "b"],
     "nested": {"k": "v"}},
    {"unicode": "caf\u00e9 \u276e", "quote": 'a"b'},
    [],
    "a string",
    17,
])
def test_asst_call_serializes_arguments_as_json_string(arguments):
    # The declared hint is dict, but the implementation is a straight
    # json.dumps; pin that any JSON-serializable payload round-trips.
    fn = _asst_call({"name": "t", "arguments": arguments})["tool_calls"][0]["function"]
    assert fn["arguments"] == json.dumps(arguments)
    assert json.loads(fn["arguments"]) == arguments


def test_asst_call_explicit_none_arguments_becomes_json_null():
    fn = _asst_call({"name": "t", "arguments": None})["tool_calls"][0]["function"]
    assert fn["arguments"] == "null"


def test_asst_call_ignores_unrelated_call_keys():
    out = _asst_call({"id": "orig", "name": "edit", "arguments": {"a": 1},
                      "extra": "ignored"})
    assert set(out) == {"role", "content", "tool_calls"}
    tc = out["tool_calls"][0]
    assert set(tc) == {"id", "type", "function"}
    assert tc["id"] == "call_1"        # always the canonical id, not call["id"]
    assert tc["function"]["name"] == "edit"


def test_asst_call_requires_name():
    with pytest.raises(KeyError, match="name"):
        _asst_call({"arguments": {}})


def test_asst_call_propagates_json_serialization_errors():
    with pytest.raises(TypeError):
        _asst_call({"name": "t", "arguments": {"bad": object()}})


def test_asst_call_is_pure_and_deterministic():
    call = {"name": "t", "arguments": {"a": 1}}
    before = copy.deepcopy(call)
    first = _asst_call(call)
    second = _asst_call(call)
    assert call == before
    assert first == second
    assert first is not second
    assert first["tool_calls"][0]["function"] is not second["tool_calls"][0]["function"]
    # Mutating the result must not reach the input.
    first["tool_calls"][0]["function"]["name"] = "changed"
    assert call["name"] == "t"


# --- _normalize_prompt ------------------------------------------------------

def test_normalize_prompt_empty_list_passes_through_without_to_hermes():
    raw: list[dict] = []
    with patch.object(repair_mix, "to_hermes") as hermes:
        out = _normalize_prompt(raw)
    assert out is raw
    hermes.assert_not_called()


def test_normalize_prompt_already_normalized_messages_pass_through_by_identity():
    raw = [
        {"role": "system", "content": "s"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "edit", "arguments": "{}"},
        }]},
        {"role": "tool", "content": "done", "tool_call_id": "c1"},
    ]
    before = copy.deepcopy(raw)
    with patch.object(repair_mix, "to_hermes") as hermes:
        out = _normalize_prompt(raw)
    assert out is raw
    assert raw == before
    hermes.assert_not_called()


def test_normalize_prompt_parts_based_delegates_with_empty_system():
    raw = [{"role": "user", "parts": [{"type": "text", "text": "hi"}]}]
    normalized = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]
    with patch.object(repair_mix, "to_hermes",
                      return_value={"messages": normalized}) as hermes:
        out = _normalize_prompt(raw)
    hermes.assert_called_once_with(raw, system="")
    assert out == normalized
    assert out is normalized        # the helper's list is returned verbatim


def test_normalize_prompt_any_parts_message_triggers_full_conversion():
    raw = [
        {"role": "user", "content": "already normalized"},
        {"role": "assistant", "parts": [{"type": "text", "text": "raw"}]},
    ]
    with patch.object(repair_mix, "to_hermes",
                      return_value={"messages": ["converted"]}) as hermes:
        assert _normalize_prompt(raw) == ["converted"]
    hermes.assert_called_once_with(raw, system="")


@pytest.mark.parametrize("parts", [[], None, "", 0])
def test_normalize_prompt_parts_key_presence_alone_triggers_conversion(parts):
    # The guard checks `"parts" in m`, not the value's truthiness.
    raw = [{"role": "user", "parts": parts}]
    with patch.object(repair_mix, "to_hermes",
                      return_value={"messages": ["converted"]}) as hermes:
        assert _normalize_prompt(raw) == ["converted"]
    hermes.assert_called_once_with(raw, system="")


def test_normalize_prompt_requires_to_hermes_messages_key():
    raw = [{"role": "user", "parts": []}]
    with patch.object(repair_mix, "to_hermes", return_value={}):
        with pytest.raises(KeyError, match="messages"):
            _normalize_prompt(raw)


def test_normalize_prompt_real_conversion_is_chat_shaped_and_pure():
    raw = [
        {"id": "h1", "role": "user", "agent": "cli",
         "parts": [{"type": "text", "text": "run the script"}]},
        {"id": "h2", "role": "assistant",
         "parts": [{"type": "tool", "tool": "execute_code", "call_id": "c1",
                    "input": {"code": "x=1"}}]},
        {"id": "h3", "role": "tool", "agent": "cli",
         "parts": [{"type": "tool_result", "output": "1", "call_id": "c1"}]},
    ]
    before = copy.deepcopy(raw)
    out = _normalize_prompt(raw)

    assert raw == before            # no mutation of the mined record
    assert out is not raw
    assert out[0] == {"role": "system", "content": "You are a helpful assistant."}
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert all("content" in m for m in out)
    asst = out[2]
    assert asst["content"]
    assert asst["tool_calls"][0]["id"] == "c1"
    assert asst["tool_calls"][0]["function"]["name"] == "execute_code"
    assert json.loads(asst["tool_calls"][0]["function"]["arguments"]) == {"code": "x=1"}
    assert out[3]["content"] == "1"
    assert out[3]["tool_call_id"] == "c1"


# --- file-backed helpers, kept inside tmp_path ------------------------------

def test_iter_messages_mix_skips_blank_lines(tmp_path):
    f = tmp_path / "mix.jsonl"
    valid = {"messages": [{"role": "user", "content": "a"}]}
    f.write_text("\n" + json.dumps(valid) + "\n   \n\t\n"
                 + json.dumps({"messages": []}) + "\n")
    assert list(iter_messages_mix(f)) == [valid, {"messages": []}]


def test_iter_messages_mix_is_lazy(tmp_path):
    f = tmp_path / "mix.jsonl"
    rows = iter_messages_mix(f)
    f.write_text(json.dumps({"a": 1}) + "\n")   # file opened on first next()
    assert next(rows) == {"a": 1}


def test_build_dpo_mix_skips_blank_lines(tmp_path):
    pair = {
        "prompt_messages": [{"role": "user", "content": "go"}],
        "chosen_call": {"name": "edit", "arguments": {"x": 1}},
        "rejected_call": {"name": "edit", "arguments": {"x": 2}},
    }
    line = json.dumps(pair)
    repairs = tmp_path / "repairs.jsonl"
    repairs.write_text("\n" + line + "\n  \n\t\n" + line + "\n")
    out = tmp_path / "out.jsonl"
    assert build_dpo_mix(repairs, out) == 2
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 2
    assert all(set(r) == {"prompt", "chosen", "rejected"} for r in rows)


def test_validate_messages_mix_counts_all_malformed_shapes(tmp_path):
    rows = [
        {"messages": [{"role": "user", "content": "ok"}]},  # valid
        {"messages": []},                                   # empty list
        {"messages": "not a list"},                         # wrong type
        {"foo": "bar"},                                     # missing key
        ["not", "a", "dict"],                               # non-dict row
    ]
    f = tmp_path / "mix.jsonl"
    f.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert validate_messages_mix(f) == {"total": 5, "malformed": 4}


def test_validate_messages_mix_skips_blank_lines(tmp_path):
    f = tmp_path / "mix.jsonl"
    f.write_text("\n" + json.dumps({"messages": [{"role": "system", "content": "s"}]})
                 + "\n  \n")
    assert validate_messages_mix(f) == {"total": 1, "malformed": 0}
