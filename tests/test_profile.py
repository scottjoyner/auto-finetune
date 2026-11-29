"""Hermetic tests for src.profile.

The helper tests are pure (in-memory fixtures only); the CLI-level tests use
pytest's ``tmp_path`` so they never touch a real cleaned/analysis directory.
No network, GPU, DB, model downloads or shared filesystem state are used.
"""
from __future__ import annotations

import json

import pytest
from conftest import make_cfg

from src import profile as P

# ---------------------------------------------------------------------------
# _estimate_tokens
# ---------------------------------------------------------------------------

def test_estimate_tokens_empty_and_scaling():
    assert P._estimate_tokens("") == 0
    assert P._estimate_tokens("   \n\t ") == 0
    assert P._estimate_tokens("a b c d e") == 6  # int(5 * 1.3)
    assert P._estimate_tokens("one two three four five six seven eight nine ten") == 13
    assert P._estimate_tokens("a b") < P._estimate_tokens("a b c d e f g h")


# ---------------------------------------------------------------------------
# _code_complexity
# ---------------------------------------------------------------------------

def test_code_complexity_counts_lines_comments_and_control_flow():
    text = (
        "// js comment\n"
        "/* block */\n"
        "# py comment\n"
        "\n"
        "if x:\n"
        "  while y:\n"
        "    pass"
    )
    assert P._code_complexity(text) == {
        "n_lines": 7,
        "n_code_lines": 3,
        "n_blank_lines": 1,
        "n_comment_lines": 3,
        "cyclomatic_complexity": 3,  # if + while + 1
        "max_nesting_depth": 2,
    }


def test_code_complexity_nesting_resets_on_blank_and_return():
    text = (
        "def f():\n"
        "    if x:\n"
        "\n"
        "    return 1\n"
        "class C:\n"
        "    def m(self):\n"
        "        pass"
    )
    result = P._code_complexity(text)
    assert result["n_lines"] == 7
    assert result["n_code_lines"] == 6
    assert result["n_blank_lines"] == 1
    assert result["cyclomatic_complexity"] == 2  # if + 1
    assert result["max_nesting_depth"] == 2


def test_code_complexity_empty_text_and_except_clause():
    assert P._code_complexity("") == {
        "n_lines": 1,
        "n_code_lines": 0,
        "n_blank_lines": 1,
        "n_comment_lines": 0,
        "cyclomatic_complexity": 1,
        "max_nesting_depth": 0,
    }
    result = P._code_complexity("try:\n    pass\nexcept ValueError:\n    pass")
    assert result["cyclomatic_complexity"] == 2  # except + 1
    assert result["max_nesting_depth"] == 2


# ---------------------------------------------------------------------------
# _language_detect
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, language", [
    ("def foo(): pass", "python"),
    ("import os", "python"),
    ("from x import y", "python"),
    ("function bar() {}", "javascript"),
    ("const x = 1", "javascript"),
    ("let x = 1", "javascript"),
    ('import {x} from "m"', "javascript"),
    ("func main() {}", "go"),
    ("package main", "go"),
    ('import (\n"fmt"\n)', "go"),
    ("fn main() {}", "rust"),
    ("let mut x = 1", "rust"),
    ("impl Foo", "rust"),
    ("public class Foo {}", "java"),
    ("private int x;", "java"),
    ("@Override", "java"),
    ("#include <stdio.h>", "c"),
    ("#define X 1", "c"),
    ("void main() {}", "c"),
    ("<html><body></body></html>", "html"),
    ("<div>hi</div>", "html"),
    ("<script>alert(1)</script>", "html"),
    ("SELECT * FROM t", "sql"),
    ("insert into t values (1)", "sql"),
    ("UPDATE t SET x = 1", "sql"),
    ("DELETE FROM t", "sql"),
    ("---", "markdown"),
    ("**bold**", "markdown"),
    ("```python", "markdown"),
    ("just plain prose", "text"),
    ("", "text"),
])
def test_language_detect_patterns(text, language):
    assert P._language_detect(text) == language


def test_language_detect_precedence():
    # Earlier patterns win when a snippet contains markers for several languages.
    assert P._language_detect("const x = 1\ndef foo(): pass") == "python"
    assert P._language_detect("let x = 1\nfn main() {}") == "javascript"
    assert P._language_detect("package main\nfn f() {}") == "go"
    assert P._language_detect("#include <stdio.h>\n```c") == "c"
    assert P._language_detect("SELECT x\n**bold**") == "sql"


# ---------------------------------------------------------------------------
# _file_type_stats
# ---------------------------------------------------------------------------

def test_file_type_stats_empty_sessions():
    assert P._file_type_stats([]) == {"extensions": {}, "languages": {}}


def test_file_type_stats_collects_extensions_and_languages():
    sessions = [
        {"messages": [
            {"parts": [
                {"input": {"filePath": "/a/B.PY", "path": "noext",
                           "filename": 42, "file": "script.JS"}},
                {"input": ["not", "a", "dict"]},
                {"type": "text", "text": "def foo(): pass"},
                {"type": "text", "text": "SELECT * FROM t"},
                {"type": "text"},
                {"type": "tool", "input": {"file": "notes.md"}, "output": "ok"},
            ]},
        ]},
        {"messages": [
            {"parts": [
                {"input": {"filePath": "/b.py"}},
                {"type": "text", "text": "def bar(): pass"},
            ]},
        ]},
        {},  # session without messages is skipped safely
    ]
    stats = P._file_type_stats(sessions)
    assert stats["extensions"] == {".py": 2, ".js": 1, ".md": 1}
    assert stats["languages"] == {"python": 2, "sql": 1, "text": 1}


def test_file_type_stats_caps_extensions_at_twenty():
    ext_parts = [{"input": {"file": f"/x/f{i}.ext{i}"}} for i in range(25)]
    stats = P._file_type_stats([{"messages": [{"parts": ext_parts}]}])
    assert len(stats["extensions"]) == 20
    assert sum(stats["extensions"].values()) == 20  # five entries were dropped


# ---------------------------------------------------------------------------
# _session_length_stats
# ---------------------------------------------------------------------------

def test_session_length_stats_empty():
    assert P._session_length_stats([]) == {}


def test_session_length_stats_counts_text_tools_and_input_strings():
    sessions = [
        {"messages": [
            {"parts": [{"type": "text", "text": "one two"}]},
            {"parts": [
                {"type": "text", "text": "three four five"},
                {"type": "tool", "tool": "edit",
                 "input": {"path": "a.py", "count": 3, "note": "six seven"},
                 "output": "eight"},
                {"type": "tool", "tool": "bash",
                 "input": "not a dict", "output": 123},
                {"type": "reasoning", "text": "ignored words"},
            ]},
        ]},
        {"messages": [
            {"parts": [{"type": "text", "text": "alpha beta gamma delta"}]},
        ]},
    ]
    stats = P._session_length_stats(sessions)
    assert stats["n_sessions"] == 2
    assert stats["total_tokens"] == 14
    assert stats["avg_tokens"] == 7
    assert stats["median_tokens"] == 9
    assert stats["min_tokens"] == 5
    assert stats["max_tokens"] == 9
    assert stats["p90_tokens"] == 9
    assert stats["p95_tokens"] == 9
    assert stats["avg_messages"] == 1.5
    assert stats["avg_tools"] == 1.0
    assert stats["token_histogram"] == {"5-5": 1, "8-9": 1}


def test_session_length_stats_zero_token_sessions():
    sessions = [{}, {}]  # no messages at all
    stats = P._session_length_stats(sessions)
    assert stats["n_sessions"] == 2
    assert stats["total_tokens"] == 0
    assert stats["min_tokens"] == stats["max_tokens"] == 0
    assert stats["avg_messages"] == 0.0
    assert stats["avg_tools"] == 0.0
    assert stats["token_histogram"] == {"0": 2}


# ---------------------------------------------------------------------------
# _histogram
# ---------------------------------------------------------------------------

def test_histogram_empty_and_single_value():
    assert P._histogram([]) == {}
    assert P._histogram([5, 5, 5]) == {"5": 3}


def test_histogram_bins_and_upper_clamp():
    assert P._histogram([0, 10], bins=2) == {"0-5": 1, "5-10": 1}
    assert P._histogram([0, 1, 2, 3], bins=2) == {"0-1": 2, "1-3": 2}
    # The maximum value is always folded into the final bucket.
    hist = P._histogram(list(range(20)), bins=3)
    assert sum(hist.values()) == 20
    assert hist["12-19"] == 7  # values 13..19 all land in the last bucket


# ---------------------------------------------------------------------------
# _topic_clusters / profile_sessions
# ---------------------------------------------------------------------------

def _session(sid, user_text=None, assistant_text=None):
    messages = []
    if user_text is not None:
        messages.append({"role": "user",
                         "parts": [{"type": "text", "text": user_text}]})
    if assistant_text is not None:
        messages.append({"role": "assistant",
                         "parts": [{"type": "text", "text": assistant_text}]})
    return {"session_id": sid, "messages": messages}


def test_topic_clusters_empty():
    assert P._topic_clusters([]) == {
        "n_clusters": 0,
        "top_keywords": {},
        "cluster_sizes": {},
        "cluster_examples": {},
    }


def test_topic_clusters_groups_sessions_and_examples():
    sessions = [
        _session("s1", "database migration for database"),
        _session("s2", "database rollback"),
        _session("s3", "rollback and testing"),
        _session("s4", assistant_text="database"),  # assistant text is ignored
        _session("s5"),                             # no messages
        _session("s6", "!!! 123"),                  # no 3+ letter words
    ]
    result = P._topic_clusters(sessions)
    assert result["top_keywords"] == {
        "database": 2, "rollback": 2, "migration": 1, "testing": 1,
    }
    assert result["cluster_sizes"] == {"database": 2, "rollback": 1, "other": 3}
    assert result["cluster_examples"] == {
        "database": ["s1", "s2"],
        "rollback": ["s3"],
        "other": ["s4", "s5", "s6"],
    }
    assert result["n_clusters"] == 3


def test_topic_clusters_honours_max_clusters():
    sessions = [_session(f"s{i}", word) for i, word in
                enumerate(("alpha", "bravo", "charlie", "delta"))]
    result = P._topic_clusters(sessions, max_clusters=2)
    # top_keywords reports the global top 30; only clustering is capped.
    assert result["top_keywords"] == {"alpha": 1, "bravo": 1,
                                      "charlie": 1, "delta": 1}
    assert result["cluster_sizes"] == {"alpha": 1, "bravo": 1, "other": 2}
    assert result["n_clusters"] == 3


def test_profile_sessions_combines_sections():
    sessions = [_session("s1", "database rollback"),
                _session("s2", "database migration")]
    result = P.profile_sessions(sessions)
    assert set(result) == {"length_stats", "file_stats", "topics"}
    assert result["length_stats"] == P._session_length_stats(sessions)
    assert result["file_stats"] == P._file_type_stats(sessions)
    assert result["topics"] == P._topic_clusters(sessions)
    assert result["topics"]["cluster_sizes"]["database"] == 2


def test_profile_sessions_empty():
    assert P.profile_sessions([]) == {
        "length_stats": {},
        "file_stats": {"extensions": {}, "languages": {}},
        "topics": {"n_clusters": 0, "top_keywords": {},
                   "cluster_sizes": {}, "cluster_examples": {}},
    }


# ---------------------------------------------------------------------------
# main(): still hermetic because it only reads/writes tmp_path
# ---------------------------------------------------------------------------

def test_main_no_sessions_returns_zero(tmp_path, capsys):
    cleaned = tmp_path / "cleaned"
    cleaned.mkdir()
    cfg = make_cfg(paths={"cleaned_dir": str(cleaned)})
    assert P.main(cfg, label="missing", out_dir=str(tmp_path / "analysis")) == 0
    assert "no sessions found" in capsys.readouterr().out
    assert not (tmp_path / "analysis").exists()


def test_main_profiles_label_and_writes_json(tmp_path, capsys):
    cleaned = tmp_path / "cleaned"
    label_dir = cleaned / "demo"
    label_dir.mkdir(parents=True)
    (label_dir / "a.json").write_text(json.dumps(_session(
        "s1", "database rollback")))
    (label_dir / "b.json").write_text("{not valid json")
    cfg = make_cfg(paths={"cleaned_dir": str(cleaned)})

    assert P.main(cfg, label="demo", out_dir=None) == 0
    out_path = tmp_path / "analysis" / "dataset-profile.json"
    assert out_path.is_file()
    profile = json.loads(out_path.read_text())
    assert profile["length_stats"]["n_sessions"] == 1
    assert profile["topics"]["top_keywords"] == {"database": 1, "rollback": 1}
    out = capsys.readouterr().out
    assert "profiling 1 sessions" in out
    assert "profile written to" in out


def test_main_recurses_all_labels_and_deduplicates(tmp_path):
    cleaned = tmp_path / "cleaned"
    for label, sid in (("one", "s1"), ("two", "s2")):
        d = cleaned / label
        d.mkdir(parents=True)
        (d / "session.json").write_text(json.dumps(_session(sid, "database")))
    # A duplicate of s1 with fewer messages must be dropped by _dedup_by_session.
    (cleaned / "one" / "duplicate.json").write_text(json.dumps(
        {"session_id": "s1", "messages": []}))
    (cleaned / "two" / "broken.json").write_text("{not valid json")
    cfg = make_cfg(paths={"cleaned_dir": str(cleaned)})
    out_dir = tmp_path / "out"

    assert P.main(cfg, out_dir=str(out_dir)) == 0
    profile = json.loads((out_dir / "dataset-profile.json").read_text())
    assert profile["length_stats"]["n_sessions"] == 2
    assert profile["topics"]["cluster_sizes"]["database"] == 2
