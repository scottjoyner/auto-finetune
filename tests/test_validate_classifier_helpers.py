"""Hermetic tests for the pure helpers in ``src.validate_classifier``.

The classifier-validation harness has two kinds of surface: a file-backed
sampling/CLI layer (already covered by ``test_validate_classifier.py``) and a
set of small decision helpers. This file pins the latter:

  * ``_view`` builds a hand-labeling trace from a session dict and never
    touches the world outside that dict (proved by an I/O-bomb test);
  * ``score``'s nested ``_truthy`` / ``_err_axis`` helpers decide the two error
    axes, and its bucket/difficulty rollups, are driven with scripted ndjson
    rows; every path stays under pytest's ``tmp_path``.

No network, DB, GPU, subprocess, clock, environment variable or real corpus
is used. Sampling with ``build_sheet`` and CLI dispatch are out of scope here.
"""
from __future__ import annotations

import builtins
import json
import random
import socket
import subprocess
from pathlib import Path

import pytest

from src import validate_classifier as vc

_MISSING = object()


# --- in-memory record builders ----------------------------------------------

def _part(tool=None, inp=None, ptype=None, text=None, **extra):
    """Build one message part. ``None`` means 'omit this key'."""
    p = dict(extra)
    if ptype is not None:
        p["type"] = ptype
    if tool is not None:
        p["tool"] = tool
    if inp is not None:
        p["input"] = inp
    if text is not None:
        p["text"] = text
    return p


def _msg(role, *parts):
    return {"role": role, "parts": list(parts)}


def _rec(*msgs):
    return {"session_id": "s1", "source": "opencode", "messages": list(msgs)}


# --- _view: compact trace for hand-labeling -------------------------------- #

def test_view_empty_or_partial_records_are_safe():
    for rec in ({}, {"messages": []}, _rec(), _rec({"role": "user"}),
                _rec(_msg("user"))):
        assert vc._view(rec) == ("", [])


@pytest.mark.parametrize("tool,inp,expected", [
    ("write", {"filePath": "/repo/src/a.py"}, "write(a.py)"),
    ("edit", {"path": "dir/b.ts"}, "edit(b.ts)"),
    ("patch", {"file": "c.rs"}, "patch(c.rs)"),
    # filePath wins over the other two keys.
    ("str_replace_editor", {"filePath": "/x/z.py", "path": "ignored.py"},
     "str_replace_editor(z.py)"),
    ("create_file", {}, "create_file(?)"),
    ("write_file", None, "write_file(?)"),
    ("update_file", {"filePath": ""}, "update_file(?)"),
])
def test_view_edit_tool_uses_basename_of_first_available_path(tool, inp, expected):
    rec = _rec(_msg("assistant", _part(tool, inp=inp)))
    assert vc._view(rec) == ("", [expected])


@pytest.mark.parametrize("tool,inp,expected", [
    ("terminal", {"command": "pytest -q"}, "terminal:pytest -q"),
    ("bash", {"code": "echo hi"}, "bash:echo hi"),
    ("python", {"code": "print(1)"}, "python:print(1)"),
    ("execute", {"command": "x" * 60}, "execute:" + "x" * 50),
    ("sh", {}, "sh:"),
    ("jupyter", None, "jupyter:"),
])
def test_view_shell_and_code_tools_use_command_or_code_truncated(tool, inp, expected):
    rec = _rec(_msg("assistant", _part(tool, inp=inp)))
    assert vc._view(rec) == ("", [expected])


def test_view_unknown_tool_falls_back_to_bare_name():
    # Only edit/shell/code tools get structured rendering; every other tool
    # (including ones carrying a tempting input dict) is shown by name only.
    rec = _rec(_msg("assistant",
                    _part("read", {"filePath": "/a.py"}),
                    _part("grep", {"command": "needle"}),
                    _part("websearch", {"query": "q"}),
                    _part("mcp__custom"),
                    _part("")))
    assert vc._view(rec) == ("", ["read", "grep", "websearch", "mcp__custom"])


def test_view_takes_first_user_text_only_and_truncates_to_200():
    long_text = "a" * 250
    rec = _rec(
        _msg("user", _part(ptype="reasoning", text="not text"),
             _part(ptype="text", text=long_text),
             _part(ptype="text", text="second text part")),
        _msg("assistant", _part(ptype="text", text="assistant prose")),
        _msg("user", _part(ptype="text", text="later user request")),
    )
    first, actions = vc._view(rec)
    assert first == "a" * 200
    assert actions == []


def test_view_empty_first_text_part_does_not_latch():
    # `not first_user` lets a later text part fill the slot when the earlier
    # one is empty/missing.
    rec = _rec(_msg("user", _part(ptype="text", text=""),
                    _part(ptype="text", text="the real request")))
    assert vc._view(rec)[0] == "the real request"


def test_view_preserves_part_order_across_messages():
    rec = _rec(
        _msg("user", _part(ptype="text", text="do the thing")),
        _msg("assistant", _part("write", {"filePath": "/src/one.py"}),
             _part("terminal", {"command": "make"}), _part("read")),
        _msg("assistant", _part("python", {"code": "1+1"})),
    )
    assert vc._view(rec) == ("do the thing", [
        "write(one.py)", "terminal:make", "read", "python:1+1",
    ])


def test_view_is_pure_never_reaches_for_io(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a pure helper attempted I/O")

    monkeypatch.setattr(builtins, "open", boom)
    monkeypatch.setattr(Path, "open", boom)
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(random, "Random", boom)

    rec = _rec(_msg("user", _part(ptype="text", text="fix it")),
               _msg("assistant", _part("edit", {"filePath": "/x.py"}),
                    _part("bash", {"command": "pytest"}), _part("read")))
    expected = ("fix it", ["edit(x.py)", "bash:pytest", "read"])
    assert vc._view(rec) == expected
    assert vc._view(rec) == expected  # no hidden accumulation between calls


# --- sheet + score helpers -------------------------------------------------- #

def _row(**overrides):
    """A fully labeled row; ``_MISSING`` removes a key entirely."""
    row = {
        "session_id": "s1",
        "pred_bucket": "reasoning", "true_bucket": "reasoning",
        "pred_is_error": False,
        "true_is_error": "false", "true_cmd_error": "false",
        "pred_difficulty": "easy", "true_difficulty": "easy",
    }
    for key, value in overrides.items():
        if value is _MISSING:
            row.pop(key, None)
        else:
            row[key] = value
    return row


def _score(tmp_path, rows, *, blanks=False, name="sheet.jsonl"):
    """Score a scripted ndjson sheet. ``blanks`` interleaves empty lines."""
    text = "\n".join(json.dumps(r) for r in rows)
    if blanks:
        text = "\n\n" + text.replace("\n", "\n\n") + "\n"
    else:
        text += "\n"
    path = tmp_path / name
    path.write_text(text)
    return vc.score(str(path))


# --- score: the two error axes ---------------------------------------------- #

TRUE_VALUES = ["true", " TRUE ", "1", 1, "yes", "YEs", "t", True]
FALSE_VALUES = ["false", "FALSE", "0", 0, "no", "f", False, "off", "maybe"]


def test_score_truthy_parsing_accepts_only_documented_spellings(tmp_path):
    # Truth is compared as a *string*: bool("false") would be True, so the
    # helper must normalize first. Numeric 1/0 and case/whitespace variants
    # are accepted exactly as documented.
    rows = [_row(true_cmd_error=v, pred_is_error=True,
                 true_is_error=_MISSING, true_bucket="debug",
                 pred_bucket="debug") for v in TRUE_VALUES + FALSE_VALUES]
    m = _score(tmp_path, rows, blanks=True)
    cmd = m["cmd_error"]
    assert (cmd["tp"], cmd["fp"], cmd["fn"], cmd["tn"]) == (
        len(TRUE_VALUES), len(FALSE_VALUES), 0, 0)
    assert cmd["precision"] == round(len(TRUE_VALUES) / len(rows), 3)
    assert cmd["recall"] == 1.0
    # No row has a true_is_error label, so that axis is independently empty.
    assert m["session_failure"] == {
        "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}


def test_score_error_axis_skips_missing_and_blank_truth(tmp_path):
    rows = [
        _row(true_cmd_error=_MISSING, true_is_error="true",
             pred_is_error=True),  # scored on the session axis only
        _row(true_cmd_error="", true_is_error=_MISSING),
        _row(true_cmd_error=None, true_is_error=_MISSING),
        _row(true_cmd_error="false", true_is_error=_MISSING,
             pred_is_error=False),  # the only scored cmd row -> tn
    ]
    m = _score(tmp_path, rows)
    assert m["cmd_error"] == {
        "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": 0, "tn": 1}
    assert m["session_failure"] == {
        "precision": 1.0, "recall": 1.0, "tp": 1, "fp": 0, "fn": 0, "tn": 0}


def test_score_error_axes_are_independent_and_round_to_three(tmp_path):
    # cmd axis: tp=2, fp=1, fn=2, tn=3 -> P=2/3, R=2/4.
    # session axis (all truth false): fp=3, tn=5 -> P=R=0.
    rows = [
        _row(pred_is_error=True, true_cmd_error="true", true_is_error="false"),
        _row(pred_is_error="true", true_cmd_error="yes", true_is_error="false"),
        _row(pred_is_error=True, true_cmd_error="false", true_is_error="false"),
        _row(pred_is_error="false", true_cmd_error="true", true_is_error="false"),
        _row(pred_is_error=False, true_cmd_error="TRUE", true_is_error="false"),
        _row(pred_is_error=False, true_cmd_error="false", true_is_error="false"),
        _row(pred_is_error=False, true_cmd_error="0", true_is_error="false"),
        _row(pred_is_error=0, true_cmd_error="no", true_is_error="false"),
    ]
    m = _score(tmp_path, rows)
    assert m["cmd_error"] == {
        "precision": 0.667, "recall": 0.5, "tp": 2, "fp": 1, "fn": 2, "tn": 3}
    assert m["session_failure"] == {
        "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 3, "fn": 0, "tn": 5}


# --- score: buckets, difficulty, empty sheets ------------------------------- #

def test_score_bucket_report_covers_union_with_zero_denominators(tmp_path):
    rows = [
        _row(pred_bucket="debug", true_bucket="debug"),
        _row(pred_bucket="debug", true_bucket="reasoning"),
        _row(pred_bucket="reasoning", true_bucket="reasoning"),
        _row(pred_bucket="web", true_bucket="docs"),
    ]
    m = _score(tmp_path, rows)
    assert m["n_labeled"] == 4
    assert m["bucket_accuracy"] == 0.5
    assert list(m["bucket_per_bucket"]) == ["debug", "docs", "reasoning", "web"]
    assert m["bucket_per_bucket"]["debug"] == {
        "precision": 0.5, "recall": 1.0, "support": 1}
    assert m["bucket_per_bucket"]["reasoning"] == {
        "precision": 1.0, "recall": 0.5, "support": 2}
    # Truth-only bucket: no predictions -> P=R=0; prediction-only: no support.
    assert m["bucket_per_bucket"]["docs"] == {
        "precision": 0.0, "recall": 0.0, "support": 1}
    assert m["bucket_per_bucket"]["web"] == {
        "precision": 0.0, "recall": 0.0, "support": 0}


def test_score_bucket_metrics_round_to_two_decimals(tmp_path):
    rows = [
        _row(pred_bucket="debug", true_bucket="debug"),
        _row(pred_bucket="debug", true_bucket="reasoning"),
        _row(pred_bucket="debug", true_bucket="reasoning"),
    ]
    m = _score(tmp_path, rows)
    assert m["bucket_accuracy"] == 0.333
    assert m["bucket_per_bucket"]["debug"] == {
        "precision": 0.33, "recall": 1.0, "support": 1}
    assert m["bucket_per_bucket"]["reasoning"] == {
        "precision": 0.0, "recall": 0.0, "support": 2}


def test_score_difficulty_uses_exact_string_equality(tmp_path):
    rows = [
        _row(pred_difficulty="hard", true_difficulty="hard"),
        _row(pred_difficulty="easy", true_difficulty="EASY"),
        _row(pred_difficulty="medium", true_difficulty=""),
    ]
    m = _score(tmp_path, rows)
    assert m["difficulty_accuracy"] == 0.333


def test_score_empty_or_unlabeled_sheet_is_all_zeros(tmp_path, capsys):
    empty = _score(tmp_path, [], blanks=True)
    assert empty == {
        "n_labeled": 0, "bucket_accuracy": 0.0, "bucket_per_bucket": {},
        "cmd_error": {"precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0,
                      "fn": 0, "tn": 0},
        "session_failure": {"precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0,
                            "fn": 0, "tn": 0},
        "difficulty_accuracy": 0.0,
    }
    out = capsys.readouterr().out
    assert "labeled sessions : 0\n" in out
    assert "bucket accuracy : 0.0\n" in out
    assert "difficulty acc   : 0.0\n" in out
    assert "  debug" not in out

    # Rows without a true_bucket are skipped wholesale, even when they carry
    # other labels that would otherwise score.
    unlabeled = [
        _row(true_bucket="", pred_is_error=True, true_cmd_error="true"),
        _row(true_bucket=_MISSING, pred_bucket="debug",
             pred_difficulty="hard", true_difficulty="easy"),
    ]
    assert _score(tmp_path, unlabeled, name="unlabeled.jsonl") == empty


def test_score_report_layout(tmp_path, capsys):
    rows = [
        _row(pred_bucket="debug", true_bucket="debug",
             pred_is_error=True, true_cmd_error="true", true_is_error="false",
             pred_difficulty="hard", true_difficulty="hard"),
        _row(pred_bucket="debug", true_bucket="reasoning",
             pred_is_error=False, true_cmd_error="false", true_is_error="true",
             pred_difficulty="easy", true_difficulty="easy"),
    ]
    m = _score(tmp_path, rows)
    assert m["bucket_accuracy"] == 0.5
    assert m["difficulty_accuracy"] == 1.0
    assert m["cmd_error"]["tp"] == 1 and m["cmd_error"]["tn"] == 1
    assert m["session_failure"]["fp"] == 1 and m["session_failure"]["fn"] == 1

    out = capsys.readouterr().out.splitlines()
    assert out == [
        "labeled sessions : 2",
        "bucket accuracy : 0.5",
        "per-bucket (precision / recall / support):",
        f"  {'debug':18s} P=0.50 R=1.00 n=1",
        f"  {'reasoning':18s} P=0.00 R=0.00 n=1",
        "COMMAND-error   : precision=1.0 recall=1.0 "
        "(tp=1 fp=0 fn=0 tn=1)  [pred=has_error]",
        "SESSION-failure : precision=0.0 recall=0.0 "
        "(tp=0 fp=1 fn=1 tn=0)  [pred=has_error, mis-scoped]",
        "difficulty acc   : 1.0",
    ]
