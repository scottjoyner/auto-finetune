"""Hermetic tests for the pure helpers in :mod:`src.format_dataset`.

Everything here runs entirely in memory: no filesystem, network, database,
GPU or model access. It covers defensive/edge-case branches of the rendering,
template-conversion, windowing and resolver helpers that the existing
format tests do not reach.
"""
from __future__ import annotations

import json

import pytest

from src import format_dataset as F


def _text(role: str, text: str) -> dict:
    return {"role": role, "parts": [{"type": "text", "text": text}]}


# ── _render_part: defensive inputs ────────────────────────────────────────────
@pytest.mark.parametrize("part", [None, 42, "text", [], True])
def test_render_part_non_dict_is_empty(part):
    assert F._render_part(part) == ""


@pytest.mark.parametrize("part", [
    {},
    {"type": ""},
    {"type": None},
    {"type": 123},
    {"type": ["text"]},
])
def test_render_part_missing_or_nonstring_type_is_empty(part):
    assert F._render_part(part) == ""


@pytest.mark.parametrize("part_type", ["text", "reasoning"])
def test_render_part_textlike_without_text_key_is_empty(part_type):
    assert F._render_part({"type": part_type}) == ""


def test_render_part_unknown_type_is_empty():
    assert F._render_part({"type": "step-start"}) == ""


# ── _render_part: tool / patch details ────────────────────────────────────────
def test_render_part_tool_defaults():
    # No tool/call_id/input: defaults are applied and the marker is literal.
    assert F._render_part({"type": "tool"}) == (
        '<tool_call name="tool" call_id="">\n\n\\u276E\\u276E\\u276E')


@pytest.mark.parametrize("inp", [
    {"cmd": "ls"},
    ["a", "b"],
])
def test_render_part_tool_container_input_is_indented_json(inp):
    rendered = F._render_part({"type": "tool", "tool": "bash", "call_id": "c",
                               "input": inp})
    assert json.dumps(inp, indent=2) in rendered


def test_render_part_tool_scalar_input_is_stringified():
    rendered = F._render_part({"type": "tool", "input": 7})
    assert "\n7\n" in rendered


@pytest.mark.parametrize("output", [None, "", 0, False])
def test_render_part_tool_falsy_output_has_no_result_block(output):
    assert "<tool_result>" not in F._render_part({"type": "tool", "output": output})


def test_render_part_tool_dict_output_is_indented_json():
    rendered = F._render_part({"type": "tool", "tool": "t", "output": {"k": "v"}})
    assert "<tool_result>" in rendered
    assert json.dumps({"k": "v"}, indent=2) in rendered


def test_render_part_patch_default_files():
    assert F._render_part({"type": "patch"}) == (
        '<patch files="">\n(diff applied)\n</patch>')


def test_render_part_patch_multiple_files():
    rendered = F._render_part({"type": "patch", "files": ["a.py", "b.py"]})
    assert rendered.startswith('<patch files="a.py, b.py">')
    assert rendered.endswith("</patch>")


# ── _render_message: defensive inputs ─────────────────────────────────────────
@pytest.mark.parametrize("message", [None, 3, "x", []])
def test_render_message_non_dict_is_empty(message):
    assert F._render_message(message) == ""


@pytest.mark.parametrize("parts", [None, "x", {"type": "text"}, 5])
def test_render_message_parts_not_list_is_empty(parts):
    assert F._render_message({"parts": parts}) == ""


def test_render_message_strips_outer_whitespace():
    message = {"parts": [{"type": "text", "text": "  hi  "}]}
    assert F._render_message(message) == "hi"


def test_render_message_ignores_empty_parts():
    message = {"parts": [
        "",
        None,
        {"type": "step-start"},  # renders to ""
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]}
    assert F._render_message(message) == "a\nb"


# ── _extract_tool_calls ───────────────────────────────────────────────────────
def test_extract_tool_calls_defaults():
    calls = F._extract_tool_calls({"parts": [{"type": "tool"}]})
    assert calls == [{
        "id": "",
        "type": "function",
        "function": {"name": "unknown", "arguments": "{}"},
    }]


def test_extract_tool_calls_multiple_and_ignores_non_tools():
    message = {"parts": [
        {"type": "text", "text": "note"},
        {"type": "tool", "tool": "a", "call_id": "1", "input": {"x": 1}},
        {"type": "tool_result", "output": "z"},
        {"type": "tool", "tool": "b", "call_id": "2", "input": [1]},
    ]}
    calls = F._extract_tool_calls(message)
    assert [c["function"]["name"] for c in calls] == ["a", "b"]
    assert [c["id"] for c in calls] == ["1", "2"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"x": 1}
    assert json.loads(calls[1]["function"]["arguments"]) == [1]


def test_extract_tool_calls_empty_parts():
    assert F._extract_tool_calls({"parts": []}) == []


# ── _extract_tool_results ─────────────────────────────────────────────────────
def test_extract_tool_results_from_tool_result_part():
    message = {"parts": [
        {"type": "tool_result", "output": "OUT", "call_id": "c9"}]}
    assert F._extract_tool_results(message) == [
        {"role": "tool", "content": "OUT", "tool_call_id": "c9"}]


def test_extract_tool_results_defaults():
    # A missing output is json-encoded (an empty JSON string), not None.
    message = {"parts": [{"type": "tool_result"}]}
    assert F._extract_tool_results(message) == [
        {"role": "tool", "content": '""', "tool_call_id": ""}]


def test_extract_tool_results_non_string_output_is_json_encoded():
    message = {"parts": [{"type": "tool", "output": [1, 2], "call_id": "c"}]}
    assert F._extract_tool_results(message)[0]["content"] == "[1, 2]"


def test_extract_tool_results_ignores_outputless_and_non_tool_parts():
    message = {"parts": [
        {"type": "tool", "tool": "t", "input": {}},
        {"type": "text", "text": "x"},
    ]}
    assert F._extract_tool_results(message) == []


# ── to_chatml ─────────────────────────────────────────────────────────────────
def test_to_chatml_empty_messages_is_system_only():
    assert F.to_chatml([], "SYS") == [{"role": "system", "content": "SYS"}]


def test_to_chatml_non_assistant_roles_become_user():
    messages = [
        {"role": "tool", "parts": [{"type": "text", "text": "tool"}]},
        {"role": "system", "parts": [{"type": "text", "text": "nested"}]},
    ]
    assert F.to_chatml(messages, "") == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "tool"},
        {"role": "user", "content": "nested"},
    ]


def test_to_chatml_skips_blank_content():
    messages = [
        {"role": "user", "parts": [{"type": "step-start"}]},
        _text("assistant", ""),
        _text("user", "kept"),
    ]
    assert F.to_chatml(messages, "S") == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "kept"},
    ]


# ── to_sharegpt ───────────────────────────────────────────────────────────────
def test_to_sharegpt_no_system_message_when_system_empty():
    assert F.to_sharegpt([_text("user", "hi")], "") == [
        {"from": "human", "value": "hi"}]


def test_to_sharegpt_skips_blank_content():
    messages = [
        {"role": "user", "parts": [{"type": "step-start"}]},
        _text("assistant", "yo"),
    ]
    assert F.to_sharegpt(messages, "S") == [
        {"from": "system", "value": "S"},
        {"from": "gpt", "value": "yo"},
    ]


# ── to_alpaca ─────────────────────────────────────────────────────────────────
def test_to_alpaca_no_system_prefix_when_empty():
    out = F.to_alpaca([_text("user", "q"), _text("assistant", "a")], "")
    assert out == {"instruction": "q", "input": "", "output": "a"}


def test_to_alpaca_no_turns_is_empty():
    assert F.to_alpaca([], "SYS") == {
        "instruction": "SYS\n\n", "input": "", "output": ""}


def test_to_alpaca_uses_last_assistant_and_joins_extra_user_turns():
    messages = [
        _text("user", "q1"),
        _text("user", "q2"),
        _text("user", "q3"),
        _text("assistant", "a1"),
        _text("assistant", "a2"),
    ]
    assert F.to_alpaca(messages, "S") == {
        "instruction": "S\n\nq1",
        "input": "q2\nq3",
        "output": "a2",
    }


def test_to_alpaca_skips_blank_content():
    messages = [
        {"role": "user", "parts": [{"type": "step-start"}]},
        _text("assistant", ""),
        _text("user", "q"),
        _text("assistant", "a"),
    ]
    assert F.to_alpaca(messages, "") == {
        "instruction": "q", "input": "", "output": "a"}


# ── to_hermes ─────────────────────────────────────────────────────────────────
def test_to_hermes_assistant_without_tool_calls_has_no_tool_calls_key():
    out = F.to_hermes([_text("assistant", "plain")], "")
    assert out["messages"][1] == {"role": "assistant", "content": "plain"}


def test_to_hermes_blank_assistant_is_still_emitted():
    # Unlike the user role, to_hermes appends assistant turns unconditionally.
    out = F.to_hermes(
        [{"role": "assistant", "parts": [{"type": "step-start"}]}], "S")
    assert out["messages"] == [
        {"role": "system", "content": "S"},
        {"role": "assistant", "content": ""},
    ]


def test_to_hermes_tool_result_part_type():
    messages = [{"role": "tool", "parts": [
        {"type": "tool_result", "output": "OUT", "call_id": "c7"}]}]
    out = F.to_hermes(messages, "")
    assert out["messages"][1] == {
        "role": "tool", "content": "OUT", "tool_call_id": "c7"}


def test_to_hermes_unknown_role_is_ignored():
    messages = [
        {"role": "meta", "parts": [{"type": "text", "text": "nope"}]},
        _text("user", "yes"),
    ]
    out = F.to_hermes(messages, "")
    assert [m["role"] for m in out["messages"]] == ["system", "user"]


def test_to_hermes_multiple_tool_calls_and_results():
    messages = [
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "a", "call_id": "1", "input": {"x": 1}},
            {"type": "tool", "tool": "b", "call_id": "2", "input": {"y": 2}},
        ]},
        {"role": "tool", "parts": [
            {"type": "tool", "tool": "a", "call_id": "1", "output": "o1"},
            {"type": "tool_result", "call_id": "2", "output": "o2"},
        ]},
    ]
    out = F.to_hermes(messages, "")
    assistant, result1, result2 = out["messages"][1:]
    assert [c["function"]["name"] for c in assistant["tool_calls"]] == ["a", "b"]
    assert [c["id"] for c in assistant["tool_calls"]] == ["1", "2"]
    assert result1 == {"role": "tool", "content": "o1", "tool_call_id": "1"}
    assert result2 == {"role": "tool", "content": "o2", "tool_call_id": "2"}


# ── _window_messages ──────────────────────────────────────────────────────────
def test_window_max_turns_takes_precedence_over_max_chars():
    messages = [_text("user", "x" * 100) for _ in range(6)]
    wins = F._window_messages(messages, 2, 1)
    # step = max_turns // 2 == 1, so windows start at every message; max_chars
    # is ignored entirely when max_turns is set.
    assert wins == [messages[i:i + 2] for i in range(6)]
    assert len(wins[0]) == 2 and len(wins[-1]) == 1


def test_window_max_turns_one():
    messages = [_text("user", str(i)) for i in range(3)]
    assert F._window_messages(messages, 1, 0) == [[m] for m in messages]


def test_window_empty_messages_no_budget():
    assert F._window_messages([], 0, 0) == [[]]


def test_window_max_chars_keeps_oversized_single_message():
    first = _text("user", "x" * 50)
    second = _text("user", "y")
    wins = F._window_messages([first, second], 0, 10)
    # The first message alone exceeds the budget; end > start guards against
    # dropping it entirely.
    assert wins[0] == [first]
    assert wins[1] == [second]


def test_window_max_chars_windows_overlap_by_one():
    messages = [_text("user", "x" * 10) for _ in range(5)]
    # Budget 25 fits two messages (20 chars) but not three (30).
    wins = F._window_messages(messages, 0, 25)
    assert wins[0] == messages[:2]
    assert wins[1][0] is messages[1]


# ── _format_window ────────────────────────────────────────────────────────────
def test_format_window_unknown_template_falls_back_to_chatml():
    out = F._format_window([_text("user", "q")], "not-a-template", "S")
    assert out == {"messages": [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q"},
    ]}


def test_format_window_exact_shapes():
    messages = [_text("user", "q"), _text("assistant", "a")]

    chatml = F._format_window(messages, "chatml", "S")
    assert list(chatml) == ["messages"]
    assert [m["role"] for m in chatml["messages"]] == ["system", "user", "assistant"]

    sharegpt = F._format_window(messages, "sharegpt", "S")
    assert list(sharegpt) == ["conversations"]
    assert [m["from"] for m in sharegpt["conversations"]] == ["system", "human", "gpt"]

    assert F._format_window(messages, "alpaca", "S") == {
        "instruction": "S\n\nq", "input": "", "output": "a"}

    hermes = F._format_window(messages, "hermes", "")
    assert list(hermes) == ["messages"]
    assert hermes["messages"][0] == {
        "role": "system", "content": "You are a helpful assistant."}


# ── _resolve_decontaminate (in-process resolution, no IO) ─────────────────────
def test_resolve_decontaminate_prefers_local_override(monkeypatch):
    sentinel = lambda rows, bench: ([], [], None)
    monkeypatch.setattr(F, "decontaminate", sentinel)
    assert F._resolve_decontaminate() is sentinel


def test_resolve_decontaminate_prefers_audit_when_local_is_original(monkeypatch):
    import src.audit as audit

    sentinel = lambda rows, bench: (rows, [], None)
    monkeypatch.setattr(F, "decontaminate", F._ORIGINAL_DECONTAMINATE)
    monkeypatch.setattr(audit, "decontaminate", sentinel)
    assert F._resolve_decontaminate() is sentinel


def test_resolve_decontaminate_returns_none_without_any_resolver(monkeypatch):
    import src.audit as audit

    monkeypatch.setattr(F, "decontaminate", None)
    monkeypatch.setattr(audit, "decontaminate", None, raising=False)
    assert F._resolve_decontaminate() is None
