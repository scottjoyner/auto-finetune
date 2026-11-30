"""Hermetic tests for the pure helpers in src.extract_opencode.

These exercise ``_safe_json``, ``_build_part`` and ``_validate_db_path`` in
isolation: no SQLite DB, no network, no ambient filesystem state (the only
on-disk checks use pytest's isolated ``tmp_path``), and no global mutation.
"""
from __future__ import annotations

import pytest

from src import extract_opencode as E

# ---------------------------------------------------------------------------
# _safe_json
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1, "b": [2, 3]}', {"a": 1, "b": [2, 3]}),
        ("[1, 2, 3]", [1, 2, 3]),
        ('"hello"', "hello"),
        ("42", 42),
        ("true", True),
        ("false", False),
        ("  {\"nested\": {\"x\": 1}}  ", {"nested": {"x": 1}}),
    ],
)
def test_safe_json_parses_valid_json(text, expected):
    assert E._safe_json(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "not json",
        "{",
        '{"a": }',
        "[1, 2,",
        None,  # non-str input is swallowed just like malformed JSON
        123,
        {"already": "dict"},
    ],
)
def test_safe_json_returns_none_for_invalid_input(text):
    assert E._safe_json(text) is None


# ---------------------------------------------------------------------------
# _build_part
# ---------------------------------------------------------------------------

def test_build_part_text():
    assert E._build_part({"type": "text", "text": "hello"}) == {
        "type": "text",
        "text": "hello",
    }


def test_build_part_text_missing_text_defaults_to_empty_string():
    assert E._build_part({"type": "text"}) == {"type": "text", "text": ""}


def test_build_part_ignores_extra_keys_for_known_types():
    part = E._build_part({"type": "text", "text": "hi", "callID": "noise"})
    assert part == {"type": "text", "text": "hi"}


def test_build_part_reasoning():
    assert E._build_part({"type": "reasoning", "text": "thinking"}) == {
        "type": "reasoning",
        "text": "thinking",
    }


def test_build_part_reasoning_missing_text():
    assert E._build_part({"type": "reasoning"}) == {
        "type": "reasoning",
        "text": "",
    }


def test_build_part_tool_maps_state_fields():
    d = {
        "type": "tool",
        "tool": "edit",
        "callID": "c1",
        "state": {
            "status": "completed",
            "input": {"file": "a.py"},
            "output": "ok",
        },
    }
    assert E._build_part(d) == {
        "type": "tool",
        "tool": "edit",
        "call_id": "c1",
        "status": "completed",
        "input": {"file": "a.py"},
        "output": "ok",
    }


@pytest.mark.parametrize("state", [None, {}])
def test_build_part_tool_missing_or_null_state(state):
    d = {"type": "tool", "tool": "read"}
    if state is not None:
        d["state"] = state
    assert E._build_part(d) == {
        "type": "tool",
        "tool": "read",
        "call_id": None,
        "status": None,
        "input": None,
        "output": None,
    }


def test_build_part_patch():
    assert E._build_part({"type": "patch", "hash": "abc", "files": ["a.py"]}) == {
        "type": "patch",
        "hash": "abc",
        "files": ["a.py"],
    }


def test_build_part_patch_missing_fields():
    assert E._build_part({"type": "patch"}) == {
        "type": "patch",
        "hash": None,
        "files": None,
    }


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        ({"type": "step-start", "snapshot": []}, {"type": "step-start", "snapshot": []}),
        ({"type": "step-finish", "cost": 1}, {"type": "step-finish", "cost": 1}),
        ({"type": "compaction", "digest": "x"}, {"type": "compaction", "digest": "x"}),
        ({"type": "custom"}, {"type": "custom"}),
        ({"foo": "bar"}, {"type": None, "foo": "bar"}),
    ],
)
def test_build_part_unknown_type_copies_markers(d, expected):
    assert E._build_part(d) == expected


# ---------------------------------------------------------------------------
# _validate_db_path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["", None, 123, [], {}])
def test_validate_db_path_rejects_non_string_or_empty(bad):
    with pytest.raises(ValueError, match="non-empty string"):
        E._validate_db_path(bad)


def test_validate_db_path_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="database not found"):
        E._validate_db_path(str(tmp_path / "nope.db"))


def test_validate_db_path_directory(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        E._validate_db_path(str(tmp_path))


def test_validate_db_path_returns_file_path_unchanged(tmp_path):
    db = tmp_path / "agent.db"
    db.write_bytes(b"")
    assert E._validate_db_path(str(db)) == str(db)


def test_validate_db_path_expands_user(monkeypatch, tmp_path):
    db = tmp_path / "agent.db"
    db.write_bytes(b"")
    monkeypatch.setattr(E.os.path, "expanduser", lambda p: str(db))
    assert E._validate_db_path("~/agent.db") == str(db)
