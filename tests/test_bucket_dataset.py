"""Hermetic tests for the pure helpers in src.bucket_dataset.

_tool_names, bucket_example and BEHAVIOR_GROUPS are filesystem-free: they take
plain dicts and return values without touching disk, network, the clock or any
external service. Every case below is deterministic and order-independent.
"""
from __future__ import annotations

import copy

import pytest

from src.bucket_dataset import BEHAVIOR_GROUPS, _tool_names, bucket_example


# --- _tool_names ------------------------------------------------------------

def test_tool_names_empty_messages():
    assert _tool_names([]) == set()


@pytest.mark.parametrize("messages", [
    [{}],
    [{"role": "user", "content": "no tools here"}],
    [{"tool_calls": None}],
    [{"tool_calls": []}],
])
def test_tool_names_no_tool_calls(messages):
    assert _tool_names(messages) == set()


def test_tool_names_openai_style_function_name():
    msgs = [{"tool_calls": [{"function": {"name": "read_file"}}]}]
    assert _tool_names(msgs) == {"read_file"}


def test_tool_names_flat_style_name():
    """A call without a `function` wrapper is read as the function itself."""
    msgs = [{"tool_calls": [{"name": "write_file"}]}]
    assert _tool_names(msgs) == {"write_file"}


def test_tool_names_collects_across_messages_and_dedupes():
    msgs = [
        {"tool_calls": [{"function": {"name": "read_file"}}]},
        {"tool_calls": []},
        {"tool_calls": [
            {"function": {"name": "write_file"}},
            {"function": {"name": "read_file"}},
        ]},
    ]
    assert _tool_names(msgs) == {"read_file", "write_file"}


@pytest.mark.parametrize("tc", [
    "a_plain_string",
    42,
    None,
    {"function": None},
    {"function": {"arguments": {}}},  # function dict with no name
    {},                               # flat dict with no name
])
def test_tool_names_unknown_for_malformed_calls(tc):
    assert _tool_names([{"tool_calls": [tc]}]) == {"unknown"}


def test_tool_names_explicit_none_name_is_preserved():
    """`unknown` is the fallback for a missing key, not for an explicit None."""
    msgs = [{"tool_calls": [{"function": {"name": None}}]}]
    assert _tool_names(msgs) == {None}


# --- bucket_example ---------------------------------------------------------

@pytest.mark.parametrize("example", [
    {},
    {"messages": []},
    {"messages": [{"role": "user", "content": "hi"}]},
])
@pytest.mark.parametrize("overlap", [False, True])
def test_bucket_example_without_tools_is_general(example, overlap):
    assert bucket_example(example, overlap=overlap) == ["general"]


def test_bucket_example_non_overlap_picks_first_tool_alphabetically():
    ex = {"messages": [{"tool_calls": [
        {"function": {"name": "write_file"}},
        {"function": {"name": "execute_code"}},
        {"function": {"name": "read_file"}},
    ]}]}
    assert bucket_example(ex) == ["tool:execute_code"]


def test_bucket_example_non_overlap_ignores_behavior_groups():
    """Even a tool in a known behavior group yields only its per-tool bucket."""
    ex = {"messages": [{"tool_calls": [{"function": {"name": "kg_query"}}]}]}
    assert bucket_example(ex) == ["tool:kg_query"]


def test_bucket_example_non_overlap_unknown_tool():
    ex = {"messages": [{"tool_calls": ["not-a-dict"]}]}
    assert bucket_example(ex) == ["tool:unknown"]


def test_bucket_example_overlap_returns_groups_and_tool_buckets_sorted():
    ex = {"messages": [{"tool_calls": [
        {"function": {"name": "read_file"}},
        {"function": {"name": "execute_code"}},
        {"function": {"name": "kg_query"}},
    ]}]}
    assert bucket_example(ex, overlap=True) == [
        "code_execution",
        "filesystem",
        "knowledge_graph",
        "tool:execute_code",
        "tool:kg_query",
        "tool:read_file",
    ]


def test_bucket_example_overlap_unmapped_tool_gets_only_tool_bucket():
    ex = {"messages": [{"tool_calls": [{"function": {"name": "custom_tool"}}]}]}
    assert bucket_example(ex, overlap=True) == ["tool:custom_tool"]


def test_bucket_example_overlap_dedupes_repeated_tools():
    ex = {"messages": [
        {"tool_calls": [{"function": {"name": "read_file"}}]},
        {"tool_calls": [{"function": {"name": "read_file"}}]},
    ]}
    assert bucket_example(ex, overlap=True) == ["filesystem", "tool:read_file"]


def test_bucket_example_overlap_unknown_tool_has_no_behavior_group():
    ex = {"messages": [{"tool_calls": [{}]}]}
    assert bucket_example(ex, overlap=True) == ["tool:unknown"]


def test_bucket_example_does_not_mutate_example():
    ex = {"messages": [{"tool_calls": [
        {"function": {"name": "write_file"}},
        {"function": {"name": "terminal"}},
    ]}]}
    original = copy.deepcopy(ex)
    bucket_example(ex)
    bucket_example(ex, overlap=True)
    assert ex == original


# --- BEHAVIOR_GROUPS --------------------------------------------------------

def test_behavior_groups_values_are_nonempty_sets_of_strings():
    assert BEHAVIOR_GROUPS
    for label, tools in BEHAVIOR_GROUPS.items():
        assert isinstance(label, str) and label
        assert isinstance(tools, set) and tools
        assert all(isinstance(tool, str) and tool for tool in tools)


@pytest.mark.parametrize("tool, group", [
    ("read_file", "filesystem"),
    ("terminal", "code_execution"),
    ("kg_query", "knowledge_graph"),
    ("skill_view", "memory"),
    ("delegate_task", "planning"),
    ("session_search", "session"),
    ("browser_navigate", "browser"),
    ("sophia_voice_status", "voice"),
    ("send_message", "messaging"),
])
def test_behavior_groups_representative_membership(tool, group):
    assert tool in BEHAVIOR_GROUPS[group]
