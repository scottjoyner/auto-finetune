"""Hermetic, branch-complete tests for :mod:`src.parsers`.

``src.parsers`` is a pure library: it has no ``main()``/CLI entry point and
performs no filesystem, network, subprocess or clock IO. Every case below is
driven by in-memory strings; an IO-bomb test monkeypatches the usual IO
boundaries to prove the parsers never reach for them. No fixture, tmp_path,
real corpus, environment variable or external service is used.
"""
from __future__ import annotations

import builtins
import os
import runpy
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from src import parsers as P

SEP = "\u276e\u276e\u276e"          # the real U+276E separator used by the datasets
ESC_SEP = "\\u276E\\u276E\\u276E"  # its literal, backslash-escaped serialized form


# --- _safe_json -------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('  {"a": [1, 2]}  ', {"a": [1, 2]}),
        ('```{"a": 1}```', {"a": 1}),
        ('`\n {"a": 1} \n`', {"a": 1}),  # second chance: strip backticks, then whitespace
    ],
)
def test_safe_json_parses_valid_json(raw, expected):
    assert P._safe_json(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "not json", "{", "{'a': 1}"])
def test_safe_json_returns_none_for_invalid_json(raw):
    assert P._safe_json(raw) is None


# --- parse_tool_calls: finetune / dataset dialect ---------------------------
def test_finetune_format_with_call_id_and_separator():
    text = (
        'prefix <tool_call name="write" call_id="c1">'
        '{"filePath": "a.txt", "content": "hi"}' + SEP + ' suffix'
    )
    assert P.parse_tool_calls(text) == [
        {"name": "write", "args": {"filePath": "a.txt", "content": "hi"}}
    ]


def test_finetune_format_without_call_id_multiline_json():
    text = '<tool_call name="bash">\n{"command": "ls"}\n' + SEP
    assert P.parse_tool_calls(text) == [{"name": "bash", "args": {"command": "ls"}}]


def test_finetune_format_accepts_escaped_separator_and_multiple_calls():
    text = (
        '<tool_call name="a">{"n": 1}' + ESC_SEP
        + '<tool_call name="b" call_id="c2">{"n": 2}' + SEP
    )
    assert P.parse_tool_calls(text) == [
        {"name": "a", "args": {"n": 1}},
        {"name": "b", "args": {"n": 2}},
    ]


def test_finetune_bad_json_keeps_name_and_none_args():
    text = '<tool_call name="write" call_id="1">{not json}' + SEP
    assert P.parse_tool_calls(text) == [{"name": "write", "args": None}]


@pytest.mark.parametrize(
    "text",
    [
        "just prose, no tool calls",
        "",
        '<tool_call name="x">{"a": 1}',                 # no trailing separator
        '<tool_call name=x>{"a": 1}' + SEP,             # unquoted name
        "<tool_call>no json here</tool_call>",         # neither dialect matches
    ],
)
def test_parse_tool_calls_returns_empty_for_no_calls(text):
    assert P.parse_tool_calls(text) == []


# --- parse_tool_calls: base canonical dialect -------------------------------
def test_canonical_format_arguments_and_alias():
    text = (
        '<tool_call>{"name": "a", "arguments": {"k": 1}}</tool_call> '
        '<tool_call>{"name": "b", "args": {"k": 2}}</tool_call>'
    )
    assert P.parse_tool_calls(text) == [
        {"name": "a", "args": {"k": 1}},
        {"name": "b", "args": {"k": 2}},
    ]


@pytest.mark.parametrize(
    "inner",
    [
        "{not json}",                              # json.loads fails -> skipped
        '{"arguments": {"k": 1}}',                 # missing name
        '{"name": "", "arguments": {}}',           # blank name is not a call
    ],
)
def test_canonical_skips_unusable_blocks(inner):
    assert P.parse_tool_calls("<tool_call>" + inner + "</tool_call>") == []


def test_finetune_calls_take_precedence_over_canonical():
    text = (
        '<tool_call name="ft">{"a": 1}' + SEP
        + '<tool_call>{"name": "canonical", "arguments": {}}</tool_call>'
    )
    assert P.parse_tool_calls(text) == [{"name": "ft", "args": {"a": 1}}]


# --- _balanced_brace_spans --------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("", []),
        ("no braces here", []),
        ("{", []),                          # unmatched open brace
        ("}", []),                          # unmatched close brace
        ("{a}", [(0, 3)]),
        ("a {b {c} d} e {f}", [(2, 11), (14, 17)]),  # nested -> outermost span
        ('{"x": 1}{"y": 2}', [(0, 8), (8, 16)]),     # adjacent, independent spans
    ],
)
def test_balanced_brace_spans(text, expected):
    assert P._balanced_brace_spans(text) == expected


def test_balanced_brace_spans_slices_original_text():
    text = "a {b {c} d} e {f}"
    assert [text[s:e] for s, e in P._balanced_brace_spans(text)] == ["{b {c} d}", "{f}"]


# --- parse_native_tool_calls ------------------------------------------------
def test_native_direct_shape_and_top_level_parameters_fallback():
    direct = '{"name": "bash", "arguments": {"command": "ls"}}'
    fallback = '{"name": "bash", "parameters": {"command": "ls"}}'
    expected = [{"name": "bash", "args": {"command": "ls"}}]
    assert P.parse_native_tool_calls(direct) == expected
    assert P.parse_native_tool_calls(fallback) == expected


def test_native_function_shape_with_parameters_and_arguments_fallback():
    with_parameters = (
        '{"function": {"name": "write", "parameters": {"filePath": "a"}}}'
    )
    with_arguments = '{"function": {"name": "write", "arguments": {"filePath": "b"}}}'
    assert P.parse_native_tool_calls(with_parameters) == [
        {"name": "write", "args": {"filePath": "a"}}
    ]
    assert P.parse_native_tool_calls(with_arguments) == [
        {"name": "write", "args": {"filePath": "b"}}
    ]


def test_native_function_parameters_win_over_arguments():
    text = (
        '{"function": {"name": "x", "parameters": {"p": 1}, '
        '"arguments": {"a": 2}}}'
    )
    assert P.parse_native_tool_calls(text) == [{"name": "x", "args": {"p": 1}}]


def test_native_preserves_empty_args():
    assert P.parse_native_tool_calls('{"name": "bash", "arguments": {}}') == [
        {"name": "bash", "args": {}}
    ]


def test_native_multiple_calls_nested_args_and_noise():
    text = (
        'noise {"random": 1} '
        'call {"name": "edit", "arguments": {"old": {"a": 1}, "new": "x"}} '
        '{"function": {"name": "read", "parameters": {}}} tail'
    )
    assert P.parse_native_tool_calls(text) == [
        {"name": "edit", "args": {"old": {"a": 1}, "new": "x"}},
        {"name": "read", "args": {}},
    ]


@pytest.mark.parametrize(
    "block",
    [
        '{"name": "x", "arguments": {"k": }}',   # balanced braces, invalid JSON
        '{"name": "x", "arguments": {oops}}',
    ],
)
def test_native_skips_unparseable_blocks(block):
    assert P.parse_native_tool_calls(block) == []


@pytest.mark.parametrize(
    "block",
    [
        '{"random": 1}',                              # no name/function marker
        '{"arguments": {}}',                          # no name
        '{"name": "", "arguments": {}}',              # blank name
        '{"function": {"parameters": {}}}',           # function without a name
    ],
)
def test_native_skips_non_call_blocks(block):
    assert P.parse_native_tool_calls(block) == []


# --- purity / no CLI --------------------------------------------------------
def test_parsers_never_touch_io(monkeypatch):
    """Both public parsers must stay pure even with every IO door booby-trapped."""

    def boom(*args, **kwargs):
        raise AssertionError("a pure parser attempted I/O")

    monkeypatch.setattr(builtins, "open", boom)
    monkeypatch.setattr(Path, "open", boom)
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(os, "system", boom)
    monkeypatch.setattr(sys.stdin, "read", boom)

    finetune = '<tool_call name="a">{"k": 1}' + SEP
    native = '{"function": {"name": "b", "arguments": {}}}'
    expected_finetune = [{"name": "a", "args": {"k": 1}}]
    expected_native = [{"name": "b", "args": {}}]

    for _ in range(3):  # no hidden accumulation between calls
        assert P.parse_tool_calls(finetune) == expected_finetune
        assert P.parse_native_tool_calls(native) == expected_native


def test_module_is_a_library_with_no_cli_side_effects(monkeypatch, capsys):
    """There is no main()/CLI: executing the module as a script is silent."""
    assert not hasattr(P, "main")
    monkeypatch.delitem(sys.modules, "src.parsers", raising=False)
    namespace = runpy.run_module("src.parsers", run_name="__main__")
    assert namespace["__name__"] == "__main__"
    assert {"parse_tool_calls", "parse_native_tool_calls"} <= set(namespace)
    out, err = capsys.readouterr()
    assert (out, err) == ("", "")
