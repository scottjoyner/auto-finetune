"""Hermetic tests for the deterministic surface of ``src.verify_gap``.

The gap diagnosis is a thin layer over verifier result dicts. ``_category``
and ``categorize`` are pure functions; ``_load_jsonl`` is its only file-I/O
boundary and ``main`` is a CLI adapter around the same pure functions. All
four are exercised here with in-memory fixtures only — no real files, network,
subprocess, GPU, DB or clock. The verifier itself (``src.verify``) and CLI
dispatch are out of scope.
"""
from __future__ import annotations

import io
import json
import os

import pytest

from src import verify_gap as vg
from src.verify_gap import _category, categorize


# --- _category: pure bucket classification ----------------------------------

def test_category_source_missing_wins_over_check_details():
    # The reason short-circuit is checked before any check detail, so a
    # missing source always buckets as no_source even if checks look otherwise.
    result = {
        "reason": "source session not found",
        "checks": [
            {"ok": False, "detail": "unsupported check kind: shell"},
            {"ok": False, "detail": "file not found: /etc/x"},
        ],
    }
    assert _category(result) == "no_source"


def test_category_no_checks_is_other():
    assert _category({}) == "other"
    assert _category({"checks": []}) == "other"
    assert _category({"reason": "some other failure"}) == "other"


def test_category_unsupported_kind():
    assert _category({"checks": [
        {"ok": False, "detail": "unsupported check kind: web"},
    ]}) == "unsupported_kind"


def test_category_file_not_materialized():
    assert _category({"checks": [
        {"ok": False, "detail": "file not found: /remote/path"},
    ]}) == "file_not_materialized"


def test_category_snippet_missing():
    assert _category({"checks": [
        {"ok": False, "detail": "snippet not in a.py"},
    ]}) == "snippet_missing"


def test_category_unknown_or_absent_detail_falls_back_to_other():
    assert _category({"checks": [
        {"ok": False, "detail": "check timed out"},
    ]}) == "other"
    # A check with no detail at all must not crash the classifier.
    assert _category({"checks": [{"ok": False}]}) == "other"


def test_category_ignores_passing_checks():
    # 'ok' checks are filtered out before details are inspected, so an
    # alarming detail on a passing check cannot influence the bucket.
    assert _category({"checks": [
        {"ok": True, "detail": "unsupported check kind: shell"},
        {"ok": True, "detail": "file not found: x"},
    ]}) == "other"


def test_category_precedence_is_by_kind_not_check_order():
    failing = [
        {"ok": False, "detail": "snippet not in x"},
        {"ok": False, "detail": "file not found: x"},
        {"ok": False, "detail": "unsupported check kind: x"},
    ]
    assert _category({"checks": failing}) == "unsupported_kind"
    assert _category({"checks": list(reversed(failing))}) == "unsupported_kind"
    assert _category({"checks": failing[:2]}) == "file_not_materialized"


# --- categorize: pure rollup ------------------------------------------------

def _result(ok, **overrides):
    result = {
        "task_id": "auto-x-1",
        "ok": ok,
        "reason": "ok" if ok else "check failed",
        "bucket": "file-edit",
        "checks": [{"ok": False, "detail": "file not found: a.py"}],
    }
    result.update(overrides)
    return result


def test_categorize_empty_input():
    assert categorize([]) == {
        "n_total": 0, "n_passing": 0, "n_failing": 0,
        "counts": {}, "tasks": [],
    }


def test_categorize_all_passing():
    res = categorize([_result(True), _result(True)])
    assert res["n_total"] == 2
    assert res["n_passing"] == 2
    assert res["n_failing"] == 0
    assert res["counts"] == {}
    assert res["tasks"] == []


def test_categorize_projects_only_failing_tasks():
    rows = [
        _result(True, task_id="pass"),
        _result(False, task_id="fail", bucket="shell",
                reason="source session not found"),
    ]
    res = categorize(rows)
    assert res["n_total"] == 2
    assert res["n_passing"] == 1
    assert res["n_failing"] == 1
    assert res["counts"] == {"no_source": 1}
    assert res["tasks"] == [{
        "task_id": "fail",
        "category": "no_source",
        "bucket": "shell",
        "reason": "source session not found",
    }]


def test_categorize_missing_optional_fields_default_to_none():
    res = categorize([{"ok": False}])
    assert res["tasks"] == [{
        "task_id": None, "category": "other",
        "bucket": None, "reason": None,
    }]


def test_categorize_counts_roll_up_by_category():
    rows = [
        _result(False, task_id="f1",
                checks=[{"ok": False, "detail": "file not found: a"}]),
        _result(False, task_id="f2",
                checks=[{"ok": False, "detail": "file not found: b"}]),
        _result(False, task_id="u1",
                checks=[{"ok": False, "detail": "unsupported check kind: x"}]),
        _result(False, task_id="s1",
                checks=[{"ok": False, "detail": "snippet not in c"}]),
        _result(False, task_id="n1", reason="source session not found"),
        _result(False, task_id="o1", checks=[]),
        _result(True, task_id="p1"),
    ]
    res = categorize(rows)
    assert res["n_total"] == 7
    assert res["n_passing"] == 1
    assert res["n_failing"] == 6
    assert res["counts"] == {
        "file_not_materialized": 2,
        "unsupported_kind": 1,
        "snippet_missing": 1,
        "no_source": 1,
        "other": 1,
    }
    assert [t["task_id"] for t in res["tasks"]] == [
        "f1", "f2", "u1", "s1", "n1", "o1",
    ]


# --- _load_jsonl: I/O boundary, stubbed in memory ---------------------------

def _stub_jsonl(monkeypatch, text, exists=True):
    """Point _load_jsonl at a document in memory; no real file is touched."""
    opened = []
    monkeypatch.setattr(vg.os.path, "exists", lambda _path: exists)

    def fake_open(path, *_args, **_kwargs):
        opened.append(path)
        return io.StringIO(text)

    monkeypatch.setattr("builtins.open", fake_open)
    return opened


def test_load_jsonl_parses_rows_and_skips_blank_lines(monkeypatch):
    opened = _stub_jsonl(
        monkeypatch,
        '{"task_id": "a", "ok": true}\n\n  \n{"task_id": "b", "ok": false}\n',
    )
    assert vg._load_jsonl("report.jsonl") == [
        {"task_id": "a", "ok": True},
        {"task_id": "b", "ok": False},
    ]
    assert opened == ["report.jsonl"]


def test_load_jsonl_empty_document(monkeypatch):
    _stub_jsonl(monkeypatch, "")
    assert vg._load_jsonl("empty.jsonl") == []


def test_load_jsonl_missing_file_raises_without_opening(monkeypatch):
    opened = _stub_jsonl(monkeypatch, "", exists=False)
    with pytest.raises(FileNotFoundError, match="not found: missing.jsonl"):
        vg._load_jsonl("missing.jsonl")
    assert opened == []


def test_load_jsonl_malformed_line_propagates(monkeypatch):
    _stub_jsonl(monkeypatch, "not json\n")
    with pytest.raises(json.JSONDecodeError):
        vg._load_jsonl("bad.jsonl")


# --- main: CLI adapter over the pure rollup ---------------------------------

class _FakeCfg:
    def path(self, name):
        assert name == "analysis_dir"
        return "/fake/analysis"


def test_main_uses_explicit_report_flag(monkeypatch, capsys):
    monkeypatch.setattr(
        "src.cli._parse_str_flag",
        lambda _argv, flag: "explicit.jsonl" if flag == "--report" else None,
    )
    seen = {}

    def fake_load(path):
        seen["path"] = path
        return [
            _result(False, task_id="f1",
                    checks=[{"ok": False, "detail": "file not found: a"}]),
            _result(True, task_id="p1"),
        ]

    monkeypatch.setattr(vg, "_load_jsonl", fake_load)
    assert vg.main(_FakeCfg(), ["verify-gap", "--report=explicit.jsonl"]) == 0
    assert seen["path"] == "explicit.jsonl"
    assert capsys.readouterr().out == (
        "[verify-gap] total=2 passing=1 failing=1\n"
        f"  {'file_not_materialized':<24} 1\n"
    )


def test_main_defaults_to_analysis_dir_report(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._parse_str_flag", lambda _argv, _flag: None)
    seen = {}

    def fake_load(path):
        seen["path"] = path
        return []

    monkeypatch.setattr(vg, "_load_jsonl", fake_load)
    assert vg.main(_FakeCfg(), ["verify-gap"]) == 0
    assert seen["path"] == os.path.join("/fake/analysis", "verify-report.jsonl")
    assert capsys.readouterr().out == "[verify-gap] total=0 passing=0 failing=0\n"


def test_main_sorts_categories_by_count_descending(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._parse_str_flag", lambda _argv, _flag: "r.jsonl")
    rows = (
        [_result(False, task_id=f"f{i}",
                checks=[{"ok": False, "detail": "file not found: a"}]) for i in range(3)]
        + [_result(False, task_id=f"s{i}",
                   checks=[{"ok": False, "detail": "snippet not in a"}]) for i in range(2)]
        + [_result(False, task_id="n1", reason="source session not found")]
    )
    monkeypatch.setattr(vg, "_load_jsonl", lambda _path: rows)

    assert vg.main(_FakeCfg(), []) == 0
    assert capsys.readouterr().out == (
        "[verify-gap] total=6 passing=0 failing=6\n"
        f"  {'file_not_materialized':<24} 3\n"
        f"  {'snippet_missing':<24} 2\n"
        f"  {'no_source':<24} 1\n"
    )
