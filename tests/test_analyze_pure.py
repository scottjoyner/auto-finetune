"""Hermetic tests for the pure helpers in ``src.analyze``.

Every input here is an in-memory dict, list or string. No filesystem, network,
DB, GPU, subprocess, clock or process-wide RNG is touched, and a dedicated test
disables the I/O entry points to prove the helpers never reach for them.

``tests/test_analyze.py`` covers the file-backed pipeline (``load_sessions``,
``analyze_all``, ``benchmark_session_ids``); this file complements it by pinning
the exact contracts of the decision helpers: error-marker detection, the tool
taxonomy, intent keywords, input extraction, feature collection, the bucket /
difficulty / quality cascades, task derivation and corpus-stat aggregation.
"""
from __future__ import annotations

import builtins
import socket
import subprocess
from pathlib import Path

import pytest

from src import analyze as A


def _tool(name, inp=None, out=None):
    p = {"type": "tool", "tool": name}
    if inp is not None:
        p["input"] = inp
    if out is not None:
        p["output"] = out
    return p


def _text(role, text):
    return {"role": role, "parts": [{"type": "text", "text": text}]}


def _rec(messages, source="opencode", session_id="s1"):
    return {"source": source, "session_id": session_id, "messages": messages}


def _features(**overrides):
    """Neutral feature dict for testing the classifiers in isolation."""
    f = {
        "tool_hist": {}, "groups": {}, "exts": [], "n_turns": 0, "n_tool": 0,
        "tool_diversity": 0, "n_user_text": 0, "total_chars": 0, "intent": [],
        "has_error": False, "error_snippet": "", "distinct_files": 0,
        "first_user_text": "",
    }
    f.update(overrides)
    return f


# --- _is_error / _is_error_str: marker scanning ---------------------------- #

@pytest.mark.parametrize("marker", [
    "Traceback (most recent call last)",
    "ERROR: something broke",
    "unhandled exception occurred",
    "command not found: foo",
    "permission denied",
    "No such file or directory: 'x'",
    "SyntaxError: bad token",
    "exit code 2",
    "errno 13",
    "Module not found: foo",
    "'foo' is not recognized",
    "denied: access",
])
def test_is_error_matches_markers_case_insensitively(marker):
    assert A._is_error(marker) is True


@pytest.mark.parametrize("text", [
    "",
    "all good",
    "build failed but the rerun passed",
    "the docs mention error handling as a feature",
])
def test_is_error_ignores_benign_text(text):
    # Bare "failed"/"error" are deliberately not markers: they over-fire on
    # ordinary output. Only the specific phrases in _ERROR_MARKERS count.
    assert A._is_error(text) is False
    assert A._is_error_str(text) is None


def test_is_error_str_returns_original_text_on_match():
    assert A._is_error_str("Traceback: boom") == "Traceback: boom"


# --- _tool_error: structure-aware failure detection ------------------------ #

@pytest.mark.parametrize("out", [
    "Traceback: boom",
    {"content": "error: bad"},
    {"error": "boom"},
    {"success": False, "content": "nope"},
    '{"exit_code": 2, "output": "error: bad"}',
])
def test_tool_error_read_group_never_flags(out):
    # Read tools return file contents that routinely contain the word "error".
    assert A._tool_error("read", out) is None


def test_tool_error_dict_error_key_wins_over_exit_code():
    assert A._tool_error("shell", {"error": "connect failed", "exit_code": 0}) == "connect failed"
    assert A._tool_error("shell", {"error": 42}) == "42"


@pytest.mark.parametrize("out, expected", [
    ({"success": False, "content": "oops"}, "oops"),
    ({"success": False, "error": "bad"}, "bad"),
    ({"success": False}, "failed"),
])
def test_tool_error_dict_success_false(out, expected):
    assert A._tool_error("shell", out) == expected


@pytest.mark.parametrize("ec", [0, "0"])
def test_tool_error_dict_zero_exit_code_is_success_even_with_error_text(ec):
    # curl: (22) ... error: 422 is a success when exit_code is zero.
    out = {"exit_code": ec, "content": "curl: (22) error: 422"}
    assert A._tool_error("shell", out) is None


@pytest.mark.parametrize("ec", [1, "2", -1])
def test_tool_error_dict_nonzero_exit_code_is_a_failure(ec):
    assert A._tool_error("shell", {"exit_code": ec, "content": "oops"}) == "oops"
    assert A._tool_error("shell", {"exit_code": ec}) == f"exit_code {ec}"


@pytest.mark.parametrize("ec", [None, ""])
def test_tool_error_dict_blank_exit_code_falls_back_to_markers(ec):
    assert A._tool_error("shell", {"exit_code": ec, "content": "error: bad"}) == "error: bad"
    assert A._tool_error("shell", {"exit_code": ec, "content": "all good"}) is None
    assert A._tool_error("shell", {}) is None


def test_tool_error_json_string_zero_exit_code_is_success():
    out = '{"exit_code": 0, "output": "curl: (22) error: 422"}'
    assert A._tool_error("shell", out) is None


def test_tool_error_json_string_error_key_wins_over_blank_exit_code():
    out = '{"exit_code": "", "error": "timed out"}'
    assert A._tool_error("shell", out) == "timed out"


def test_tool_error_json_string_nonzero_exit_code_returns_raw_snippet():
    out = '{"exit_code": 3, "output": "cleanup done"}'
    assert A._tool_error("shell", out) == out


@pytest.mark.parametrize("output, expected", [
    ("Traceback: boom", "Traceback: boom"),
    ("all good", None),
])
def test_tool_error_json_string_blank_exit_code_scans_output(output, expected):
    import json

    out = json.dumps({"exit_code": "", "output": output})
    assert A._tool_error("shell", out) == expected


def test_tool_error_malformed_json_falls_back_to_substring_scan():
    bad = '{"exit_code": nope, "output": "Traceback: boom"}'
    assert A._tool_error("shell", bad) == bad
    assert A._tool_error("shell", '{"exit_code": nope}') is None


@pytest.mark.parametrize("out, expected", [
    ("  error: bad  ", "error: bad"),
    ("all good", None),
    ("", None),
])
def test_tool_error_plain_string(out, expected):
    assert A._tool_error("shell", out) == expected


@pytest.mark.parametrize("out", [None, 3, True, ["error: bad"]])
def test_tool_error_other_types_are_ignored(out):
    assert A._tool_error("shell", out) is None


# --- _group: tool taxonomy ------------------------------------------------- #

@pytest.mark.parametrize("group, names", [
    ("shell", A.SHELL_TOOLS),
    ("edit", A.EDIT_TOOLS),
    ("search", A.SEARCH_TOOLS),
    ("read", A.READ_TOOLS),
    ("web", A.WEB_TOOLS),
    ("code", A.CODE_TOOLS),
])
def test_every_taxonomy_member_maps_to_its_group(group, names):
    assert names, "empty taxonomy would silently pass"
    for name in sorted(names):
        assert A._group(name) == group
        assert A._group(name.upper()) == group


@pytest.mark.parametrize("name", ["", "mystery", "unknown_tool", "execute_shell"])
def test_group_unknown_names_are_other(name):
    assert A._group(name) == "other"


# --- _intent: keyword families --------------------------------------------- #

@pytest.mark.parametrize("tag", sorted(A._INTENT_KEYWORDS))
def test_each_intent_keyword_family_fires(tag):
    keyword = A._INTENT_KEYWORDS[tag][0]
    assert tag in A._intent(f"please {keyword} this thing")


def test_intent_is_case_insensitive_and_substring_based():
    assert A._intent("Please DEBUG the broken thing") == ["debug"]
    assert A._intent("debugger") == ["debug"]


def test_intent_returns_all_matches_in_table_order():
    text = "fix the csv export and update the README, fetch the http url"
    assert A._intent(text) == ["debug", "docs", "data", "web"]


def test_intent_no_keywords_returns_empty():
    assert A._intent("hello world") == []


# --- _exts_from_input / _paths_from_input ---------------------------------- #

@pytest.mark.parametrize("inp", [None, "a.py", 7, [], ["a.py"]])
def test_input_helpers_ignore_non_dicts(inp):
    assert A._exts_from_input(inp) == set()
    assert A._paths_from_input(inp) == set()


@pytest.mark.parametrize("key", ["filePath", "path", "filename", "file"])
def test_scalar_file_keys_are_recognized(key):
    inp = {key: "/repo/Sub/MODULE.PY"}
    assert A._exts_from_input(inp) == {".py"}
    assert A._paths_from_input(inp) == {"/repo/Sub/MODULE.PY"}


def test_filenames_list_uses_basename_for_ext_but_keeps_full_path():
    inp = {"filenames": ["/a/x.PY", "b/noext", None, 3, ""]}
    assert A._exts_from_input(inp) == {".py", ""}
    assert A._paths_from_input(inp) == {"/a/x.PY", "b/noext"}


def test_empty_string_values_are_ignored():
    inp = {"filePath": "", "filenames": []}
    assert A._exts_from_input(inp) == set()
    assert A._paths_from_input(inp) == set()


def test_multiple_keys_are_unioned():
    inp = {"filePath": "a.py", "file": ["b.md", "/c/d.tsv"]}
    assert A._exts_from_input(inp) == {".py", ".md", ".tsv"}
    assert A._paths_from_input(inp) == {"a.py", "b.md", "/c/d.tsv"}


# --- extract_features: feature collection ---------------------------------- #

def test_extract_features_empty_record_returns_neutral_features():
    assert A.extract_features({}) == _features()


def test_extract_features_counts_turns_tools_and_text():
    rec = _rec([
        _text("user", "hello"),
        {"role": "assistant", "parts": [
            {"type": "text", "text": "world"},
            _tool("Bash", {"command": "ls"}, "ok"),
        ]},
        {"role": "assistant", "parts": []},
    ])
    f = A.extract_features(rec)
    assert f["n_turns"] == 3
    assert f["n_tool"] == 1
    assert f["tool_hist"] == {"bash": 1}
    assert f["groups"] == {"shell": 1}
    assert f["tool_diversity"] == 1
    assert f["n_user_text"] == 1
    assert f["total_chars"] == 10
    assert f["first_user_text"] == "hello"


def test_extract_features_first_user_text_is_first_and_truncated():
    rec = _rec([
        _text("user", ""),
        _text("user", "A" * 400),
        _text("user", "later"),
    ])
    f = A.extract_features(rec)
    assert f["first_user_text"] == "A" * 300
    assert f["n_user_text"] == 3


def test_extract_features_patch_parts_contribute_paths_and_exts():
    rec = _rec([
        _text("user", "edit files"),
        {"role": "assistant", "parts": [
            {"type": "patch", "path": "/repo/NEW.PY", "files": ["ignored.md"]},
            {"type": "patch", "filename": "/repo/other.md"},
        ]},
    ])
    f = A.extract_features(rec)
    assert f["exts"] == [".md", ".py"]
    assert f["distinct_files"] == 2


def test_extract_features_collects_first_error_snippet_truncated():
    long_error = "Traceback: " + "x" * 300
    rec = _rec([
        _text("user", "run"),
        {"role": "assistant", "parts": [
            _tool("bash", {"command": "a"}, long_error),
            _tool("bash", {"command": "b"}, "error: second"),
        ]},
    ])
    f = A.extract_features(rec)
    assert f["has_error"] is True
    assert f["error_snippet"] == long_error[:200]


def test_extract_features_dedups_exts_paths_and_histogram():
    rec = _rec([
        _text("user", "edit"),
        {"role": "assistant", "parts": [
            _tool("write", {"filePath": "/a/x.py", "content": "1"}, "ok"),
            _tool("write", {"filePath": "/a/x.py", "content": "2"}, "ok"),
        ]},
    ])
    f = A.extract_features(rec)
    assert f["exts"] == [".py"]
    assert f["distinct_files"] == 1
    assert f["tool_hist"] == {"write": 2}
    assert f["groups"] == {"edit": 2}
    assert f["tool_diversity"] == 1


def test_extract_features_unnamed_tool_lands_in_other():
    rec = _rec([_text("user", "run"), {"role": "assistant", "parts": [_tool("")]}])
    f = A.extract_features(rec)
    assert f["tool_hist"] == {"": 1}
    assert f["groups"] == {"other": 1}


# --- classify_bucket: priority cascade ------------------------------------- #

def test_classify_bucket_web_wins_over_debug_and_edit():
    f = _features(groups={"web": 1, "edit": 2}, intent=["debug"], distinct_files=5)
    assert A.classify_bucket(f) == "web-research"


def test_classify_bucket_debug_intent_wins_over_edit():
    f = _features(groups={"edit": 1}, intent=["debug"], distinct_files=1)
    assert A.classify_bucket(f) == "debug"


@pytest.mark.parametrize("distinct, expected", [
    (0, "file-edit"), (1, "file-edit"), (2, "file-edit"),
    (3, "multi-file-refactor"), (5, "multi-file-refactor"),
])
def test_classify_bucket_edit_file_count(distinct, expected):
    f = _features(groups={"edit": 1}, distinct_files=distinct)
    assert A.classify_bucket(f) == expected


def test_classify_bucket_search_requires_no_edit_or_shell():
    assert A.classify_bucket(_features(groups={"search": 2}, n_tool=2)) == "code-search"
    assert A.classify_bucket(_features(groups={"search": 2, "edit": 1}, n_tool=3)) == "file-edit"
    assert A.classify_bucket(_features(groups={"search": 2, "shell": 1}, n_tool=3)) == "mixed"


def test_classify_bucket_shell_needs_three_calls_and_no_edit():
    assert A.classify_bucket(_features(groups={"shell": 3}, n_tool=3)) == "shell"
    assert A.classify_bucket(_features(groups={"shell": 2}, n_tool=2)) == "mixed"
    assert A.classify_bucket(_features(groups={"shell": 3, "edit": 1}, n_tool=4)) == "file-edit"


@pytest.mark.parametrize("ext", [".csv", ".tsv", ".xlsx", ".parquet", ".json"])
def test_classify_bucket_data_extensions(ext):
    f = _features(exts=[ext], groups={"python": 1}, n_tool=1)
    assert A.classify_bucket(f) == "data-analysis"


def test_classify_bucket_data_intent_wins_over_docs_ext():
    f = _features(intent=["data"], exts=[".md"], groups={"python": 1}, n_tool=1)
    assert A.classify_bucket(f) == "data-analysis"


@pytest.mark.parametrize("f", [
    _features(intent=["docs"]),
    _features(exts=[".md"]),
])
def test_classify_bucket_docs(f):
    assert A.classify_bucket(f) == "docs"


@pytest.mark.parametrize("f", [_features(), _features(n_tool=1)])
def test_classify_bucket_reasoning_when_at_most_one_tool(f):
    assert A.classify_bucket(f) == "reasoning"


def test_classify_bucket_error_falls_back_to_debug():
    assert A.classify_bucket(_features(has_error=True, n_tool=2)) == "debug"


def test_classify_bucket_error_loses_to_stronger_signals():
    f = _features(has_error=True, groups={"edit": 1}, distinct_files=1)
    assert A.classify_bucket(f) == "file-edit"


def test_classify_bucket_mixed_default():
    assert A.classify_bucket(_features(n_tool=2)) == "mixed"


# --- classify_difficulty: threshold boundaries ----------------------------- #

@pytest.mark.parametrize("turns, tc, td, expected", [
    (0, 0, 0, "easy"),
    (6, 4, 4, "easy"),
    (6, 5, 5, "medium"),
    (7, 4, 4, "medium"),
    (7, 5, 2, "medium"),
    (24, 11, 5, "medium"),
    (25, 1, 1, "hard"),
    (5, 12, 1, "hard"),
    (6, 6, 6, "hard"),
    (100, 0, 0, "hard"),
])
def test_classify_difficulty_boundaries(turns, tc, td, expected):
    f = _features(n_turns=turns, n_tool=tc, tool_diversity=td)
    assert A.classify_difficulty(f) == expected


# --- quality_flag: drop rules ---------------------------------------------- #

@pytest.mark.parametrize("f, expected", [
    (_features(n_turns=0), (False, "too_short")),
    (_features(n_turns=2, n_tool=5, n_user_text=2), (False, "too_short")),
    (_features(n_turns=3), (False, "no_content")),
    (_features(n_turns=3, n_tool=1), (True, "ok")),
    (_features(n_turns=3, n_user_text=1), (True, "ok")),
    (_features(n_turns=10, n_tool=2, n_user_text=1), (True, "ok")),
])
def test_quality_flag(f, expected):
    # The record argument is unused by the rule; a bare object proves it.
    assert A.quality_flag(f, object()) == expected


# --- _file_target: benchmark seed extraction ------------------------------- #

@pytest.mark.parametrize("inp", [None, "x", 7])
def test_file_target_ignores_non_dict_input(inp):
    assert A._file_target(inp) is None


@pytest.mark.parametrize("key", ["filePath", "path", "file", "filename"])
def test_file_target_content_keys(key):
    inp = {key: "/repo/sub/thing.py", "content": "  def f(): pass  "}
    assert A._file_target(inp) == ("thing.py", "def f(): pass")


@pytest.mark.parametrize("key", ["content", "new_string", "newString"])
def test_file_target_content_field_names(key):
    assert A._file_target({"path": "/a/b.py", key: "x = 1"}) == ("b.py", "x = 1")


def test_file_target_truncates_snippet_and_uses_basename():
    path, snippet = A._file_target({"filePath": "/repo/LONG.py", "content": "X" * 100})
    assert path == "LONG.py"
    assert snippet == "X" * 60


def test_file_target_blank_content_is_not_a_target():
    assert A._file_target({"path": "/a.py", "content": "   "}) is None


def test_file_target_prefers_first_truthy_path_key():
    inp = {"filePath": "/a/first.py", "path": "/b/second.py", "content": "x"}
    assert A._file_target(inp) == ("first.py", "x")


def test_file_target_patch_extracts_path_and_added_lines():
    patch = "--- a/old.py\n+++ b/src/new.py\n@@ -1 +1 @@\n-old\n+new line\n+second"
    assert A._file_target({"patch": patch}) == ("new.py", "new line\nsecond")


def test_file_target_patch_without_added_lines_is_none():
    patch = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1 @@\n-removed\n context"
    assert A._file_target({"patch": patch}) is None


def test_file_target_patch_without_path_is_none():
    assert A._file_target({"patch": "+added"}) is None


def test_file_target_patch_snippet_truncated():
    path, snippet = A._file_target({"patch": "+++ b/x.py\n+" + "Y" * 100})
    assert path == "x.py"
    assert snippet == "Y" * 60


def test_file_target_non_string_patch_is_ignored():
    assert A._file_target({"patch": 123}) is None


# --- derive_task: seed task construction ----------------------------------- #

def _meta(**overrides):
    m = {
        "keep": True, "bucket": "file-edit", "difficulty": "easy",
        "source": "hermes", "session_id": "h9",
        "features": _features(first_user_text="Please create a helper function for sums"),
    }
    m.update(overrides)
    return m


def _edit_rec(content="value = 1", tool="write"):
    return _rec([
        _text("user", "Please create a helper function for sums"),
        {"role": "assistant", "parts": [
            _tool(tool, {"filePath": "/repo/out.py", "content": content}, "ok"),
        ]},
    ])


def test_derive_task_requires_keep():
    assert A.derive_task(_edit_rec(), _meta(keep=False)) is None


@pytest.mark.parametrize("bucket", ["web-research", "code-search", "data-analysis",
                                    "reasoning", "mixed"])
def test_derive_task_skips_unactionable_buckets(bucket):
    assert A.derive_task(_edit_rec(), _meta(bucket=bucket)) is None


@pytest.mark.parametrize("instr", ["", "  short  ", "x" * 19])
def test_derive_task_requires_a_real_instruction(instr):
    assert A.derive_task(_edit_rec(), _meta(features=_features(first_user_text=instr))) is None


def test_derive_task_requires_an_edit_tool_target():
    rec = _rec([
        _text("user", "Please create a helper function for sums"),
        {"role": "assistant", "parts": [_tool("bash", {"command": "ls"}, "ok")]},
    ])
    assert A.derive_task(rec, _meta()) is None


@pytest.mark.parametrize("tool", sorted(A.EDIT_TOOLS))
def test_derive_task_accepts_every_edit_tool(tool):
    task = A.derive_task(_edit_rec(tool=tool), _meta())
    assert task["checks"][0]["path"] == "out.py"


def test_derive_task_skips_unusable_target_then_uses_next_edit():
    rec = _rec([
        _text("user", "Please create a helper function for sums"),
        {"role": "assistant", "parts": [
            _tool("write", {"path": "/repo/a.py", "content": "   "}, "ok"),
            _tool("edit", {"filePath": "/repo/b.py", "new_string": "value = 2"}, "ok"),
        ]},
    ])
    task = A.derive_task(rec, _meta())
    assert task["checks"][0] == {"kind": "file_contains", "path": "b.py", "expect": "value = 2"}


def test_derive_task_builds_full_task_and_truncates_instruction():
    rec = _rec([
        _text("user", "P" * 700),
        {"role": "assistant", "parts": [
            _tool("write", {"filePath": "/repo/m.py", "content": "x = 1"}, "ok"),
        ]},
    ])
    meta = _meta(features=_features(first_user_text="P" * 700), source="opencode",
                 session_id="abc", bucket="docs", difficulty="hard")
    assert A.derive_task(rec, meta) == {
        "task_id": "auto-opencode-abc",
        "kind": "exec",
        "instruction": "P" * 500,
        "checks": [{"kind": "file_contains", "path": "m.py", "expect": "x = 1"}],
        "source": "opencode",
        "bucket": "docs",
        "difficulty": "hard",
        "auto": True,
    }


# --- compute_stats: corpus rollup ------------------------------------------ #

def _row(source, bucket="shell", difficulty="easy", tool_hist=None, exts=None,
         turns=1, has_error=False, hash_=None):
    return {
        "source": source,
        "bucket": bucket,
        "difficulty": difficulty,
        "features": _features(tool_hist=tool_hist or {}, exts=exts or [],
                              n_turns=turns, has_error=has_error),
        "hash": hash_ or f"h-{source}",
    }


def test_compute_stats_empty():
    assert A.compute_stats([]) == {
        "total": 0, "by_source": {}, "by_bucket": {}, "by_difficulty": {},
        "top_tools": [], "top_exts": [], "avg_turns": 0.0, "error_rate": 0.0,
        "unique_rate": 0.0, "cross_source_overlap": 0,
    }


def test_compute_stats_aggregates_and_orders():
    metas = [
        _row("opencode", "shell", "easy", {"bash": 2}, [".py"], turns=2, hash_="h1"),
        _row("hermes", "file-edit", "hard", {"write": 1, "bash": 1}, [".py", ".md"],
             turns=4, has_error=True, hash_="h2"),
        _row("hermes", "shell", "easy", {"bash": 1}, [".py"], turns=3, hash_="h3"),
    ]
    stats = A.compute_stats(metas)
    assert stats["total"] == 3
    assert stats["by_source"] == {"hermes": 2, "opencode": 1}
    assert stats["by_bucket"] == {"shell": 2, "file-edit": 1}
    assert stats["by_difficulty"] == {"easy": 2, "hard": 1}
    assert stats["top_tools"] == [("bash", 4), ("write", 1)]
    assert stats["top_exts"] == [(".py", 3), (".md", 1)]
    assert stats["avg_turns"] == 3.0
    assert stats["error_rate"] == pytest.approx(0.333)
    assert stats["unique_rate"] == 1.0
    assert stats["cross_source_overlap"] == 0


def test_compute_stats_overlap_and_rate_rounding():
    metas = [
        _row("opencode", hash_="shared"),
        _row("hermes", hash_="shared"),
        _row("hermes", hash_="other"),
        _row("hermes", hash_="other", has_error=True),
    ]
    stats = A.compute_stats(metas)
    assert stats["cross_source_overlap"] == 1
    assert stats["error_rate"] == 0.25
    assert stats["unique_rate"] == 0.5
    assert stats["avg_turns"] == 1.0


def test_compute_stats_caps_top_lists_at_15():
    hist = {f"tool{i}": i + 1 for i in range(20)}
    exts = [f".e{i}" for i in range(20)]
    stats = A.compute_stats([_row("o", tool_hist=hist, exts=exts)])
    assert len(stats["top_tools"]) == 15
    assert len(stats["top_exts"]) == 15
    assert stats["top_tools"][0] == ("tool19", 20)


def test_compute_stats_avg_turns_rounds_to_one_decimal():
    metas = [_row("o", turns=1), _row("o", turns=1), _row("o", turns=2)]
    assert A.compute_stats(metas)["avg_turns"] == 1.3


# --- hermeticity: no helper reaches for I/O -------------------------------- #

def test_pure_helpers_never_touch_io(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("pure analyze helper attempted I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)

    rec = _rec([
        _text("user", "Please fix the broken csv export"),
        {"role": "assistant", "parts": [
            _tool("bash", {"command": "ls"}, "Traceback: boom"),
            _tool("write", {"filePath": "/repo/a.py", "content": "x = 1"}, "ok"),
        ]},
        {"type": "patch"},
    ])
    rec["messages"][-1] = {"role": "assistant", "parts": [
        {"type": "patch", "path": "/repo/b.md"},
    ]}
    f = A.extract_features(rec)
    assert f["n_tool"] == 2
    assert A._is_error("error: bad") is True
    assert A._is_error_str("all good") is None
    assert A._tool_error("shell", {"exit_code": 0, "content": "error: 422"}) is None
    assert A._tool_error("shell", '{"exit_code": 2}') == '{"exit_code": 2}'
    assert A._group("bash") == "shell"
    assert A._intent("fix this") == ["debug"]
    assert A._exts_from_input({"filePath": "a.PY"}) == {".py"}
    assert A._paths_from_input({"filePath": "a.py"}) == {"a.py"}
    assert A.classify_bucket(f) in {"debug", "data-analysis", "file-edit"}
    assert A.classify_difficulty(f) == "easy"
    assert A.quality_flag(f, rec) == (True, "ok")
    assert A._file_target({"path": "a.py", "content": "x"}) == ("a.py", "x")
    assert A.derive_task(rec, _meta(features=f))["auto"] is True
    assert A.compute_stats([_row("o")])["total"] == 1
