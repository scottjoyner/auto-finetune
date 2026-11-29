"""Hermetic edge/failure coverage for the pure helpers in src/parsers.py.

Every test uses only in-memory string literals: no filesystem, network, DB,
GPU, subprocess, environment variables, or wall clock. The helpers exercise
regex/JSON parsing only, so they are deterministic and safe to run offline.
This file complements tests/test_parsers.py (the happy-path contract tests).
"""
from __future__ import annotations

import pytest

from src import parsers as P

# --------------------------------------------------------------------------- #
# _safe_json — tolerant JSON decode fallback
# --------------------------------------------------------------------------- #

def test_safe_json_strips_backticks_and_surrounding_whitespace():
    assert P._safe_json('  ```\n{"a": 1}\n```  ') == {"a": 1}
    assert P._safe_json('`{"a": 1}`') == {"a": 1}
    assert P._safe_json('  { "a": 1 }  ') == {"a": 1}


def test_safe_json_returns_any_json_value_not_only_dicts():
    # The annotation says Optional[dict], but json.loads is returned as-is.
    assert P._safe_json("3") == 3
    assert P._safe_json("[1, 2]") == [1, 2]
    assert P._safe_json('"text"') == "text"


@pytest.mark.parametrize("raw", ["", "{not json}", "```not json```", "null"])
def test_safe_json_returns_none_for_garbage(raw):
    assert P._safe_json(raw) is None


# --------------------------------------------------------------------------- #
# parse_tool_calls — RefinedToolCallV5 dialect
# --------------------------------------------------------------------------- #

def test_parse_tool_calls_multiple_finetune_calls_preserve_order():
    text = (
        '<tool_call name="first" call_id="c1">{"n": 1}\u276e\u276e\u276e'
        '<tool_call name="second">{"n": 2}\\u276E\\u276E\\u276E'
    )
    assert P.parse_tool_calls(text) == [
        {"name": "first", "args": {"n": 1}},
        {"name": "second", "args": {"n": 2}},
    ]


def test_parse_tool_calls_finetune_wraps_json_in_backticks():
    text = '<tool_call name="x">```{"a": 1}```\u276e\u276e\u276e'
    assert P.parse_tool_calls(text) == [{"name": "x", "args": {"a": 1}}]


def test_parse_tool_calls_finetune_requires_the_separator():
    # A trailing call with no separator is not a complete finetune-format call.
    assert P.parse_tool_calls('<tool_call name="x">{"a": 1}') == []


def test_parse_tool_calls_finetune_takes_precedence_over_canonical():
    text = (
        '<tool_call name="x">{"a": 1}\u276e\u276e\u276e'
        '<tool_call>{"name": "y", "arguments": {}}</tool_call>'
    )
    assert P.parse_tool_calls(text) == [{"name": "x", "args": {"a": 1}}]


def test_parse_tool_calls_canonical_skips_malformed_json_but_keeps_valid_calls():
    text = (
        '<tool_call>\n{not json}\n</tool_call>\n'
        '<tool_call>{"name": "ok", "arguments": {"k": "v"}}</tool_call>'
    )
    assert P.parse_tool_calls(text) == [{"name": "ok", "args": {"k": "v"}}]


@pytest.mark.parametrize(
    "payload",
    ['{"arguments": {}}', '{"name": "", "arguments": {}}', '{"name": null}'],
)
def test_parse_tool_calls_canonical_requires_a_truthy_name(payload):
    assert P.parse_tool_calls(f"<tool_call>{payload}</tool_call>") == []


def test_parse_tool_calls_canonical_falls_back_to_args_key():
    text = '<tool_call>{"name": "x", "args": {"k": "v"}}</tool_call>'
    assert P.parse_tool_calls(text) == [{"name": "x", "args": {"k": "v"}}]


def test_parse_tool_calls_canonical_multiple_calls():
    text = (
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "b", "arguments": {"n": 2}}</tool_call>'
    )
    assert P.parse_tool_calls(text) == [
        {"name": "a", "args": {}},
        {"name": "b", "args": {"n": 2}},
    ]


# --------------------------------------------------------------------------- #
# _balanced_brace_spans — pure brace scanner
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text", ["", "no braces here", "{unclosed", "unopened}"])
def test_balanced_brace_spans_empty_and_unmatched(text):
    assert P._balanced_brace_spans(text) == []


def test_balanced_brace_spans_adjacent_and_nested():
    text = "{} {a:{b:1}}{c:2}"
    spans = P._balanced_brace_spans(text)
    assert spans == [(0, 2), (3, 12), (12, 17)]
    assert [text[s:e] for s, e in spans] == ["{}", "{a:{b:1}}", "{c:2}"]


# --------------------------------------------------------------------------- #
# parse_native_tool_calls — native HF function-call JSON
# --------------------------------------------------------------------------- #

def test_parse_native_function_shape_arguments_fallback():
    text = '{"function": {"name": "bash", "arguments": {"command": "ls"}}}'
    assert P.parse_native_tool_calls(text) == [
        {"name": "bash", "args": {"command": "ls"}}
    ]


def test_parse_native_top_level_parameters_fallback():
    text = '{"name": "bash", "parameters": {"command": "ls"}}'
    assert P.parse_native_tool_calls(text) == [
        {"name": "bash", "args": {"command": "ls"}}
    ]


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "bash", "arguments": }',
        '{"function": {"name": "x", "parameters": {}}',
        '{"function": {"name": "x", "parameters": {"k": }}}',
    ],
)
def test_parse_native_skips_call_shaped_unparseable_json(text):
    # These blocks contain the "name"/"function" marker but cannot be decoded.
    assert P.parse_native_tool_calls(text) == []


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "", "arguments": {}}',
        '{"name": null, "arguments": {}}',
        '{"function": {"name": "", "arguments": {}}}',
    ],
)
def test_parse_native_skips_falsy_names(text):
    assert P.parse_native_tool_calls(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"name": "ping"}', [{"name": "ping", "args": None}]),
        ('{"function": {"name": "ping"}}', [{"name": "ping", "args": None}]),
    ],
)
def test_parse_native_missing_args_is_none(text, expected):
    assert P.parse_native_tool_calls(text) == expected


def test_parse_native_multiple_mixed_blocks_preserve_order():
    text = (
        'noise {"random": 1} '
        '{"name": "a", "arguments": {}} '
        '{"function": {"name": "b", "parameters": {"k": 1}}}'
    )
    assert P.parse_native_tool_calls(text) == [
        {"name": "a", "args": {}},
        {"name": "b", "args": {"k": 1}},
    ]


def test_parse_native_preserves_deeply_nested_args():
    text = '{"name": "x", "arguments": {"a": {"b": [1, 2]}, "c": {}}}'
    assert P.parse_native_tool_calls(text) == [
        {"name": "x", "args": {"a": {"b": [1, 2]}, "c": {}}}
    ]


def test_pure_helpers_are_deterministic():
    # Repeating a call with identical in-memory input must yield the same value.
    text = (
        '<tool_call name="x">{"a": 1}\u276e\u276e\u276e'
        ' {"name": "y", "arguments": {"b": 2}}'
    )
    assert P.parse_tool_calls(text) == P.parse_tool_calls(text)
    assert P.parse_native_tool_calls(text) == P.parse_native_tool_calls(text)
    assert P._balanced_brace_spans(text) == P._balanced_brace_spans(text)
