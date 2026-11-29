"""Tests for the error-mining -> contrastive repair miner (src.contrast)."""
import json
from pathlib import Path

import pytest

from src.contrast import SHELL_TOOLS, _iter_steps, _match_key, _target_file, mine_repairs


def _rec(session_id, messages):
    return {"session_id": session_id, "source": "test", "messages": messages}


def test_target_file_variants() -> None:
    assert _target_file("write", {"filePath": "/a/b/foo.txt"}) == "foo.txt"
    assert _target_file("edit", {"path": "x/y.md"}) == "y.md"
    assert _target_file("terminal", {"command": "ls"}) is None
    assert _target_file("patch", {"patch": "--- a\n+++ b/src/z.py\n@@\n+line\n"}) == "z.py"


def test_mine_repairs_finds_self_repair(tmp_path: Path) -> None:
    # session: write foo.txt -> error result, then later edit foo.txt -> ok
    rec = _rec("s1", [
        {"role": "user", "parts": [{"type": "text", "content": "fix foo.txt"}]},
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "write",
             "input": {"filePath": "foo.txt", "content": "wrong"}}]},
        {"role": "user", "parts": [{"type": "text",
                                    "content": "error: permission denied"}]},
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "edit",
             "input": {"filePath": "foo.txt", "newText": "right"}}]},
        {"role": "user", "parts": [{"type": "text", "content": "updated foo.txt ok"}]},
    ])
    (tmp_path / "cleaned").mkdir()
    (tmp_path / "cleaned" / "test_s1.json").write_text(json.dumps(rec))
    failures = tmp_path / "failures.jsonl"
    failures.write_text(json.dumps({"session_id": "s1", "bucket": "debug"}) + "\n")
    out = tmp_path / "repairs.jsonl"

    n, tax = mine_repairs(str(tmp_path / "cleaned"), str(failures), str(out))

    assert n == 1, tax
    pr = json.loads(out.read_text().splitlines()[0])
    assert pr["rejected_call"]["name"] == "write"
    assert pr["chosen_call"]["name"] == "edit"
    assert pr["target"] == "foo.txt"
    assert pr["error_marker"] == "error:"
    assert tax["repaired"] == 1
    assert tax["by_tool"]["write"] == 1
    # prompt excludes the erroneous assistant turn (ends before it)
    assert pr["prompt_messages"][-1]["role"] == "user"


def test_mine_repairs_skips_non_target_errors(tmp_path: Path) -> None:
    # terminal failure with no file target -> no pair, counted as no_target
    rec = _rec("s2", [
        {"role": "user", "parts": [{"type": "text", "content": "run build"}]},
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "terminal", "input": {"command": "make"}}]},
        {"role": "user", "parts": [{"type": "text",
                                    "content": "make: *** error: permission denied"}]},
    ])
    (tmp_path / "cleaned").mkdir()
    (tmp_path / "cleaned" / "test_s2.json").write_text(json.dumps(rec))
    failures = tmp_path / "failures.jsonl"
    failures.write_text(json.dumps({"session_id": "s2", "bucket": "debug"}) + "\n")

    n, tax = mine_repairs(str(tmp_path / "cleaned"), str(failures),
                           str(tmp_path / "repairs.jsonl"))
    assert n == 0
    assert tax["no_target"] == 1


def test_mine_repairs_command_self_repair(tmp_path: Path) -> None:
    # terminal failure (no file target), later a *successful* terminal call
    # with a different command -> a command self-repair (only when
    # include_commands is set)
    rec = _rec("s3", [
        {"role": "user", "parts": [{"type": "text", "content": "deploy"}]},
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "terminal",
             "input": {"command": "kubectl apply -f bad.yaml"}}]},
        {"role": "user", "parts": [{"type": "text",
                                    "content": "error: no such file or directory"}]},
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "terminal",
             "input": {"command": "kubectl apply -f good.yaml"}}]},
        {"role": "user", "parts": [{"type": "text", "content": "created ok"}]},
    ])
    (tmp_path / "cleaned").mkdir()
    (tmp_path / "cleaned" / "test_s3.json").write_text(json.dumps(rec))
    failures = tmp_path / "failures.jsonl"
    failures.write_text(json.dumps({"session_id": "s3", "bucket": "debug"}) + "\n")
    out = str(tmp_path / "repairs.jsonl")

    # default: command repairs are not mined (file-target only)
    n0, tax0 = mine_repairs(str(tmp_path / "cleaned"), str(failures), out)
    assert n0 == 0 and tax0["no_target"] == 1

    # with include_commands: the errored -> fixed command is a pair
    n1, tax1 = mine_repairs(str(tmp_path / "cleaned"), str(failures), out,
                                include_commands=True)
    assert n1 == 1, tax1
    pr = json.loads(Path(out).read_text().splitlines()[0])
    assert pr["rejected_call"]["arguments"]["command"] == "kubectl apply -f bad.yaml"
    assert pr["chosen_call"]["arguments"]["command"] == "kubectl apply -f good.yaml"


# ---------------------------------------------------------------------------
# Hermetic tests of the pure helpers. These take plain dicts and return values
# without touching the filesystem, network, clock or any external service; they
# are deterministic and order-independent.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool", [
    "write", "write_file", "create_file", "update_file", "write_text",
])
def test_target_file_extracts_basename_for_write_tools(tool):
    assert _target_file(tool, {"filePath": "/a/b/foo.txt"}) == "foo.txt"
    assert _target_file(tool, {"path": "x/y.md"}) == "y.md"
    assert _target_file(tool, {"file": "bare.txt"}) == "bare.txt"


@pytest.mark.parametrize("tool", ["edit", "str_replace", "str_replace_editor"])
def test_target_file_extracts_basename_for_edit_tools(tool):
    assert _target_file(tool, {"filePath": "/a/b/foo.txt"}) == "foo.txt"
    assert _target_file(tool, {"path": "x/y.md"}) == "y.md"


@pytest.mark.parametrize("tool", [
    "write", "write_file", "create_file", "update_file", "write_text",
    "edit", "str_replace", "str_replace_editor",
])
def test_target_file_tool_name_is_case_insensitive(tool):
    assert _target_file(tool.upper(), {"filePath": "/a/b/foo.txt"}) == "foo.txt"


def test_target_file_prefers_filepath_over_path_and_file():
    inp = {"filePath": "/a/first.txt", "path": "b/second.txt", "file": "third.txt"}
    assert _target_file("write", inp) == "first.txt"


@pytest.mark.parametrize("value", [None, 42, ["foo.txt"], {"x": 1}])
def test_target_file_ignores_non_string_paths(value):
    assert _target_file("write", {"filePath": value}) is None


@pytest.mark.parametrize("tool", ["read", "bash", "terminal", "search", "", None])
def test_target_file_returns_none_without_file_target(tool):
    assert _target_file(tool, {"command": "ls", "query": "foo"}) is None


def test_target_file_patch_strips_b_prefix():
    patch = "--- a/old.py\n+++ b/src/z.py\n@@\n+line\n"
    assert _target_file("patch", {"patch": patch}) == "z.py"


def test_target_file_patch_without_b_prefix():
    assert _target_file("patch", {"patch": "+++ src/z.py\n@@\n+line\n"}) == "z.py"


def test_target_file_patch_without_header():
    assert _target_file("patch", {"patch": "@@\n+line\n"}) is None


def test_target_file_patch_with_empty_path():
    assert _target_file("patch", {"patch": "+++ \n@@\n+line\n"}) is None


def test_target_file_patch_missing_input():
    assert _target_file("patch", {}) is None


def test_match_key_file_target_wins_regardless_of_commands_flag():
    step = {"target": "foo.txt", "tool": "bash"}
    assert _match_key(step, include_commands=False) == ("file", "foo.txt")
    assert _match_key(step, include_commands=True) == ("file", "foo.txt")


@pytest.mark.parametrize("tool", sorted(SHELL_TOOLS))
def test_match_key_shell_tool_when_commands_enabled(tool):
    assert _match_key({"tool": tool}, include_commands=True) == ("tool", tool.lower())


@pytest.mark.parametrize("tool", sorted(SHELL_TOOLS))
def test_match_key_shell_tool_ignored_by_default(tool):
    assert _match_key({"tool": tool}, include_commands=False) is None


def test_match_key_lowercases_shell_tool_name():
    assert _match_key({"tool": "BASH"}, include_commands=True) == ("tool", "bash")


@pytest.mark.parametrize("tool", ["write", "edit", "read", "search", "", None])
def test_match_key_non_shell_tool_without_target_is_unmatchable(tool):
    assert _match_key({"tool": tool}, include_commands=True) is None


def test_match_key_empty_target_falls_through_to_shell_tool():
    step = {"target": "", "tool": "bash"}
    assert _match_key(step, include_commands=False) is None
    assert _match_key(step, include_commands=True) == ("tool", "bash")


def test_match_key_no_fields():
    assert _match_key({}, include_commands=True) is None


def test_iter_steps_reconstructs_call_result_pairs():
    rec = {"messages": [
        {"role": "user", "parts": [{"type": "text", "text": "do it"}]},
        {"role": "assistant", "parts": [
            {"type": "text", "text": "thinking"},
            {"type": "tool", "tool": "write", "input": {"path": "foo.txt"}},
        ]},
        {"role": "user", "parts": [
            {"type": "text", "content": "error: permission denied"},
        ]},
    ]}
    steps = _iter_steps(rec)
    assert len(steps) == 1
    step = steps[0]
    assert step["idx"] == 1
    assert step["tool"] == "write"
    assert step["input"] == {"path": "foo.txt"}
    assert step["target"] == "foo.txt"
    assert step["result"] == "error: permission denied"


def test_iter_steps_concatenates_all_result_parts():
    rec = {"messages": [
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "edit", "input": {"filePath": "a.py"}},
        ]},
        {"role": "user", "parts": [
            {"type": "text", "content": "line one "},
            {"type": "text", "text": "line two"},
        ]},
    ]}
    assert _iter_steps(rec)[0]["result"] == "line one line two"


def test_iter_steps_multiple_tools_in_one_message_share_following_result():
    rec = {"messages": [
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "write", "input": {"filePath": "a.py"}},
            {"type": "tool", "tool": "edit", "input": {"filePath": "b.py"}},
        ]},
        {"role": "user", "parts": [{"type": "text", "content": "ok"}]},
    ]}
    steps = _iter_steps(rec)
    assert [s["target"] for s in steps] == ["a.py", "b.py"]
    assert [s["idx"] for s in steps] == [0, 0]
    assert all(s["result"] == "ok" for s in steps)


def test_iter_steps_last_tool_without_following_message_has_empty_result():
    rec = {"messages": [
        {"role": "assistant", "parts": [
            {"type": "tool", "tool": "bash", "input": {"command": "ls"}},
        ]},
    ]}
    step = _iter_steps(rec)[0]
    assert step["result"] == ""
    assert step["target"] is None


def test_iter_steps_defaults_missing_input_to_empty_dict():
    rec = {"messages": [
        {"role": "assistant", "parts": [{"type": "tool", "tool": "bash"}]},
    ]}
    assert _iter_steps(rec)[0]["input"] == {}


def test_iter_steps_ignores_non_assistant_and_toolless_parts():
    rec = {"messages": [
        {"role": "user", "parts": [{"type": "tool", "tool": "write",
                                     "input": {"filePath": "ignored.py"}}]},
        {"role": "assistant", "parts": [
            {"type": "text", "text": "not a tool"},
            {"type": "reasoning", "text": "not a tool either"},
            {"type": "tool", "tool": "edit", "input": {"filePath": "kept.py"}},
        ]},
        {"role": "assistant", "parts": [{"type": "text", "content": "no tools here"}]},
    ]}
    steps = _iter_steps(rec)
    assert len(steps) == 1
    assert steps[0]["target"] == "kept.py"
    # The result is the text of the message immediately following the call,
    # irrespective of that message's role.
    assert steps[0]["result"] == "no tools here"


def test_iter_steps_handles_empty_record():
    assert _iter_steps({}) == []
