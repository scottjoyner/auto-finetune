"""Hermetic tests for the helper functions in src.verify.

Everything here runs against in-memory dictionaries, strings and ``tmp_path``
only. No real shell/subprocess, network, GPU, environment variable or path
outside the per-test temp directory is touched. The pure helpers
(``_parse_task_id``, ``_patch_added`` and ``summarize``) are driven entirely
from literals; the file-replay/check helpers are handed a ``tmp_path``
workspace so they stay isolated too.
"""
from __future__ import annotations

import pytest

from src.verify import _parse_task_id, _patch_added, _replay_file_ops, _run_check, summarize

# --- _parse_task_id (pure) --------------------------------------------------

@pytest.mark.parametrize("task_id, expected", [
    ("auto-hermes-h9", ("hermes", "h9")),
    ("auto-opencode-ses_demo", ("opencode", "ses_demo")),
    ("auto-src-sid-with-dashes", ("src", "sid-with-dashes")),
])
def test_parse_task_id_splits_source_and_session(task_id, expected):
    assert _parse_task_id(task_id) == expected


@pytest.mark.parametrize("task_id, expected", [
    ("weird", ("", "weird")),
    ("", ("", "")),
    ("AUTO-hermes-h9", ("", "AUTO-hermes-h9")),
    ("xauto-hermes-h9", ("", "xauto-hermes-h9")),
])
def test_parse_task_id_without_auto_prefix(task_id, expected):
    assert _parse_task_id(task_id) == expected


@pytest.mark.parametrize("task_id, expected", [
    ("auto-", ("", "")),
    ("auto-hermes", ("hermes", "")),
    ("auto--s1", ("", "s1")),
    ("auto-hermes-", ("hermes", "")),
])
def test_parse_task_id_malformed_ids(task_id, expected):
    assert _parse_task_id(task_id) == expected


# --- _patch_added (pure) ----------------------------------------------------

def test_patch_added_extracts_basename_and_added_lines():
    patch = (
        "--- a/foo.py\n"
        "+++ b/src/pkg/foo.py\n"
        "@@ -1,2 +1,3 @@\n"
        " context\n"
        "-old\n"
        "+new line\n"
        "+second\n"
        "\\ No newline at end of file\n"
    )
    assert _patch_added(patch) == ("foo.py", "new line\nsecond")


def test_patch_added_strips_whitespace_around_path():
    patch = "+++   b/pkg/mod.py  \n+x = 1\n"
    assert _patch_added(patch) == ("mod.py", "x = 1")


def test_patch_added_without_b_prefix():
    assert _patch_added("+++ src/plain.py\n+y\n") == ("plain.py", "y")


def test_patch_added_uses_last_plusplus_header():
    # The path is overwritten by each header, while added lines accumulate.
    patch = "+++ b/first.py\n+a\n+++ b/second.py\n+b\n"
    assert _patch_added(patch) == ("second.py", "a\nb")


def test_patch_added_treats_plusplus_without_space_as_added_line():
    # A "+++" line without the trailing space is not a header; it is just an
    # added line whose content begins with "++".
    assert _patch_added("+++ b/f.py\n+++notheader\n+x\n") == (
        "f.py", "++notheader\nx"
    )


def test_patch_added_empty_added_line_is_still_extracted():
    assert _patch_added("+++ b/f.py\n+") == ("f.py", "")


@pytest.mark.parametrize("patch", [None, "", "--- a/f.py\n-old\n", "+++ b/f.py\n"])
def test_patch_added_returns_none_pair_when_incomplete(patch):
    assert _patch_added(patch) == (None, None)


def test_patch_added_empty_b_path_is_incomplete():
    assert _patch_added("+++ b/\n+x\n") == (None, None)


# --- _run_check (uses only a tmp_path workspace) ----------------------------

@pytest.mark.parametrize("check, detail", [
    ({}, "unsupported check kind: None"),
    ({"kind": "regex"}, "unsupported check kind: regex"),
    ({"kind": "file_contains_but_not"}, "unsupported check kind: file_contains_but_not"),
])
def test_run_check_unsupported_kind_is_pure(tmp_path, check, detail):
    assert _run_check(check, str(tmp_path)) == (False, detail)


def test_run_check_file_contains_in_root(tmp_path):
    (tmp_path / "sum.py").write_text("def sum(xs):\n    return sum(xs)\n")
    check = {"kind": "file_contains", "path": "/repo/sum.py", "expect": "def sum(xs):"}
    assert _run_check(check, str(tmp_path)) == (True, "ok")


def test_run_check_file_contains_in_nested_dir(tmp_path):
    nested = tmp_path / "deep" / "dir"
    nested.mkdir(parents=True)
    (nested / "add.py").write_text("def add(a, b): return a + b\n")
    check = {"kind": "file_contains", "path": "add.py", "expect": "return a + b"}
    assert _run_check(check, str(tmp_path)) == (True, "ok")


def test_run_check_file_not_found(tmp_path):
    check = {"kind": "file_contains", "path": "missing.py", "expect": "x"}
    assert _run_check(check, str(tmp_path)) == (False, "file not found: missing.py")


def test_run_check_snippet_missing(tmp_path):
    (tmp_path / "a.py").write_text("print('hello')\n")
    check = {"kind": "file_contains", "path": "a.py", "expect": "def main"}
    assert _run_check(check, str(tmp_path)) == (False, "snippet not in a.py")


def test_run_check_empty_expect_is_a_match(tmp_path):
    (tmp_path / "a.py").write_text("anything\n")
    check = {"kind": "file_contains", "path": "a.py"}
    assert _run_check(check, str(tmp_path)) == (True, "ok")


# --- _replay_file_ops (uses only a tmp_path workspace) ----------------------

def _assistant(*parts):
    return {"role": "assistant", "parts": list(parts)}


def _tool(name, inp=None):
    return {"type": "tool", "tool": name, "input": inp or {}}


def test_replay_file_ops_write_variants(tmp_path):
    rec = {"messages": [_assistant(
        _tool("write", {"filePath": "/repo/a.py", "content": "A"}),
        _tool("write_file", {"path": "/repo/b.py", "content": "B"}),
        _tool("create_file", {"file": "c.py", "content": "C"}),
        _tool("update_file", {"filePath": "d.py", "content": "D"}),
    )]}
    written = _replay_file_ops(rec, str(tmp_path))
    assert written == ["a.py", "b.py", "c.py", "d.py"]
    assert [(p.name, p.read_text()) for p in sorted(tmp_path.iterdir())] == [
        ("a.py", "A"), ("b.py", "B"), ("c.py", "C"), ("d.py", "D")
    ]


def test_replay_file_ops_edit_variants(tmp_path):
    rec = {"messages": [_assistant(
        _tool("edit", {"filePath": "/repo/a.py", "new_string": "new A"}),
        _tool("str_replace", {"path": "b.py", "newString": "new B"}),
        _tool("STR_REPLACE_EDITOR", {"file": "c.py", "new_string": "new C"}),
    )]}
    assert _replay_file_ops(rec, str(tmp_path)) == ["a.py", "b.py", "c.py"]
    assert (tmp_path / "c.py").read_text() == "new C"


def test_replay_file_ops_patch_writes_added_lines(tmp_path):
    patch = (
        "--- a/notes.txt\n"
        "+++ b/notes.txt\n"
        "@@ -1 +1,2 @@\n"
        "-old\n"
        "+first added\n"
        "+second added\n"
    )
    rec = {"messages": [_assistant(_tool("patch", {"patch": patch}))]}
    assert _replay_file_ops(rec, str(tmp_path)) == ["notes.txt"]
    assert (tmp_path / "notes.txt").read_text() == "first added\nsecond added"


def test_replay_file_ops_skips_execution_and_non_tool_parts(tmp_path):
    rec = {"messages": [
        {"role": "user", "parts": [{"type": "text", "text": "do things"}]},
        _assistant(
            {"type": "reasoning", "text": "thinking"},
            _tool("bash", {"command": "echo hi > injected.py"}),
            _tool("python", {"code": "open('x.py', 'w')"}),
            _tool("web", {"url": "https://example.invalid"}),
            _tool("write", {"filePath": "kept.py", "content": "kept"}),
        ),
    ]}
    assert _replay_file_ops(rec, str(tmp_path)) == ["kept.py"]
    assert [p.name for p in tmp_path.iterdir()] == ["kept.py"]


@pytest.mark.parametrize("inp", [
    {"filePath": 42, "content": "x"},
    {"filePath": "a.py", "content": None},
    {"filePath": "a.py"},
    {},
])
def test_replay_file_ops_skips_non_string_path_or_content(tmp_path, inp):
    rec = {"messages": [_assistant(_tool("write", inp))]}
    assert _replay_file_ops(rec, str(tmp_path)) == []
    assert list(tmp_path.iterdir()) == []


def test_replay_file_ops_missing_messages_or_parts(tmp_path):
    assert _replay_file_ops({}, str(tmp_path)) == []
    assert _replay_file_ops({"messages": [{}]}, str(tmp_path)) == []


# --- summarize (pure) -------------------------------------------------------

def _result(ok, reason="ok", checks=None):
    return {"task_id": "auto-hermes-t", "ok": ok, "reason": reason,
            "checks": checks or []}


def test_summarize_empty():
    assert summarize([]) == {
        "n_tasks": 0,
        "sessions_found": 0,
        "checks_passed": 0,
        "unsupported_checks": 0,
        "pass_rate": 0.0,
    }


def test_summarize_counts_and_pass_rate():
    results = [_result(True), _result(False, "snippet not in a.py"),
               _result(False, "source session not found")]
    assert summarize(results) == {
        "n_tasks": 3,
        "sessions_found": 2,
        "checks_passed": 1,
        "unsupported_checks": 0,
        "pass_rate": 0.333,
    }


def test_summarize_all_pass():
    assert summarize([_result(True), _result(True)])["pass_rate"] == 1.0


def test_summarize_counts_unsupported_checks_across_results():
    results = [
        _result(False, "x", checks=[
            {"kind": "regex", "ok": False, "detail": "unsupported check kind: regex"},
            {"kind": "file_contains", "ok": True, "detail": "ok"},
        ]),
        _result(False, "x", checks=[
            {"kind": "sql", "ok": False, "detail": "unsupported check kind: sql"},
            {"kind": "other", "ok": False, "detail": "unsupported"},
        ]),
    ]
    summary = summarize(results)
    assert summary["unsupported_checks"] == 3
    assert summary["checks_passed"] == 0
    assert summary["n_tasks"] == 2


def test_summarize_pass_rate_rounds_to_three_decimals():
    results = [_result(True), _result(True), _result(False)]
    assert summarize(results)["pass_rate"] == 0.667


def test_summarize_does_not_mutate_inputs():
    checks = [{"kind": "x", "ok": False, "detail": "unsupported check kind: x"}]
    result = _result(False, "x", checks=checks)
    snapshot = (dict(result), [dict(c) for c in checks])
    summarize([result])
    assert (dict(result), [dict(c) for c in checks]) == snapshot
