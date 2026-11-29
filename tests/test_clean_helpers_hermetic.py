"""Hermetic tests for the pure helpers in src.clean.

Every test here works entirely in memory: no files, sockets, databases, clocks
or environment changes. Config instances are built from the shipped defaults
via ``make_cfg`` so nothing depends on a local config.yaml.
"""
from __future__ import annotations

import copy

import pytest
from conftest import make_cfg

from src.clean import (
    _conv_hash,
    _dedup_by_session,
    _redact_obj,
    _validate_msg,
    clean_message,
    clean_session,
    redact,
)
from src.config import Config

# ---------------------------------------------------------------------------
# redact / _redact_obj
# ---------------------------------------------------------------------------

SECRET_CASES = [
    ("api_key=abcdef1234567890abcdef", "REDACTED"),
    ("apiKey: abcdef1234567890abcdef", "REDACTED"),
    ("API_KEY = abcdef1234567890abcdef", "REDACTED"),
    ("access_token=abcdef1234567890abcdefghij", "REDACTED"),
    ("accessToken: abcdef1234567890abcdefghij", "REDACTED"),
    ("refresh_token: abcdef1234567890abcdefghij", "REDACTED"),
    ("Bearer abcdef1234567890abcdefghij", "REDACTED"),
    ("token sk-1234567890abcdefghijklmnopqrstuv", "REDACTED_OPENAI"),
    ("ghp_1234567890abcdefghijklmnopqrstuv", "REDACTED_GITHUB"),
    ("github_pat_1234567890abcdefghijklmnopqrstuv", "REDACTED_GITHUB_FINE"),
    ("-----BEGIN PRIVATE KEY-----", "REDACTED_KEY"),
    ("-----BEGIN RSA PRIVATE KEY-----", "REDACTED_KEY"),
    ("-----BEGIN EC PRIVATE KEY-----", "REDACTED_KEY"),
    ("-----BEGIN OPENSSH PRIVATE KEY-----", "REDACTED_KEY"),
    ("password: hunter2password", "REDACTED"),
    ("passwd=abcdefgh", "REDACTED"),
    ("secret: abcdefgh", "REDACTED"),
    ("AKIAABCDEFGHIJKLMNOP", "REDACTED_AWS_KEY"),
    ("xoxb-123456789012-abcdefghijkl", "REDACTED_SLACK"),
    ("xoxp-123456789012-abcdefghijkl", "REDACTED_SLACK"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abcdefghijklmnop", "REDACTED_JWT"),
    ("client_secret: abcdef1234567890abcdef", "REDACTED"),
    ("client_id=abcdef1234567890abcdef", "REDACTED"),
]


@pytest.mark.parametrize("secret,placeholder", SECRET_CASES)
def test_redact_recognizes_each_secret_family(secret, placeholder):
    out = redact(f"prefix {secret} suffix")
    assert placeholder in out
    # The secret itself never survives verbatim. (The value-based patterns can
    # greedily consume trailing text, so only the prefix is asserted stable.)
    assert secret not in out
    assert out.startswith("prefix ")


def test_redact_leaves_ordinary_text_unchanged():
    text = "Use api_key from config, then run ghp_example in tests."
    assert redact(text) == text


def test_redact_short_values_are_not_secrets():
    # Patterns require a minimum length so normal assignments survive.
    assert redact("api_key=abc") == "api_key=abc"
    assert redact("password=x") == "password=x"


def test_redact_redacts_every_match_in_a_string():
    out = redact(
        "sk-1234567890abcdefghijklmnop and ghp_1234567890abcdefghijklmnopqrstuv"
    )
    assert "REDACTED_OPENAI" in out
    assert "REDACTED_GITHUB" in out


@pytest.mark.parametrize("value", [None, 0, 42, True, 3.5, b"bytes"])
def test_redact_passes_non_strings_through(value):
    assert redact(value) == value


def test_redact_obj_walks_nested_dicts_and_lists():
    obj = {
        "plain": "hello",
        "secret": {"deep": ["api_key=abcdef1234567890abcdef", 7, None]},
        "count": 3,
    }
    out = _redact_obj(obj)
    assert out["plain"] == "hello"
    assert "REDACTED" in out["secret"]["deep"][0]
    assert out["secret"]["deep"][1:] == [7, None]
    assert out["count"] == 3


def test_redact_obj_does_not_mutate_input():
    original = {"a": ["password=abcdefgh", {"b": "sk-1234567890abcdefghijklmnopqrstuv"}]}
    snapshot = copy.deepcopy(original)
    _redact_obj(original)
    assert original == snapshot


def test_redact_obj_leaves_dict_keys_alone():
    out = _redact_obj({"api_key=abcdef1234567890abcdef": "safe"})
    assert list(out) == ["api_key=abcdef1234567890abcdef"]


def test_redact_obj_empty_containers():
    assert _redact_obj({}) == {}
    assert _redact_obj([]) == []
    assert _redact_obj("api_key=abcdef1234567890abcdef") != "api_key=abcdef1234567890abcdef"


# ---------------------------------------------------------------------------
# _validate_msg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "msg",
    [None, "text", 42, [], {}, {"parts": None}, {"parts": "text"}, {"parts": {}}],
)
def test_validate_msg_rejects_malformed_messages(msg):
    assert _validate_msg(msg) is False


def test_validate_msg_accepts_any_dict_with_list_parts():
    assert _validate_msg({"parts": []}) is True
    assert _validate_msg({"role": "user", "parts": [{"type": "text"}]}) is True


# ---------------------------------------------------------------------------
# clean_message
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("msg", [None, "text", {}, {"parts": None}])
def test_clean_message_rejects_invalid_message(msg):
    assert clean_message(msg, make_cfg()) is None


def test_clean_message_rejects_non_config():
    msg = {"role": "user", "parts": [{"type": "text", "text": "hi"}]}
    assert clean_message(msg, object()) is None
    assert clean_message(msg, None) is None


def test_clean_message_explicit_keep_reasoning_overrides_config():
    msg = {"parts": [
        {"type": "reasoning", "text": "thinking"},
        {"type": "text", "text": "answer"},
    ]}
    cfg = make_cfg()
    assert [p["type"] for p in clean_message(msg, cfg)["parts"]] == ["text"]
    assert [p["type"] for p in clean_message(msg, cfg, keep_reasoning=True)["parts"]] == [
        "reasoning", "text",
    ]

    cfg_keep = make_cfg(clean={"keep_reasoning_as_context": True})
    assert [p["type"] for p in clean_message(msg, cfg_keep)["parts"]] == ["reasoning", "text"]
    assert [p["type"] for p in clean_message(msg, cfg_keep, keep_reasoning=False)["parts"]] == [
        "text"
    ]


def test_clean_message_drop_empty_turns_can_be_disabled():
    msg = {"role": "assistant", "parts": [{"type": "step-start"}]}
    assert clean_message(msg, make_cfg()) is None
    out = clean_message(msg, make_cfg(clean={"drop_empty_turns": False}))
    assert out is not None
    assert out["parts"] == [{"type": "step-start"}]


def test_clean_message_empty_text_is_not_content():
    msg = {"parts": [{"type": "text", "text": ""}]}
    assert clean_message(msg, make_cfg()) is None


def test_clean_message_patch_and_tool_parts_count_as_content():
    for part in ({"type": "patch", "hash": "abc"}, {"type": "tool", "tool": "bash"}):
        out = clean_message({"parts": [part]}, make_cfg())
        assert out is not None
        assert out["parts"] == [part]


def test_clean_message_redacts_text_tool_and_patch_parts():
    msg = {"role": "assistant", "parts": [
        {"type": "text", "text": "api_key=abcdef1234567890abcdef"},
        {"type": "tool", "tool": "bash",
         "input": {"cmd": "echo password=abcdefgh"},
         "output": ["ghp_1234567890abcdefghijklmnopqrstuv"]},
        {"type": "patch", "text": "secret: abcdefgh"},
    ]}
    out = clean_message(msg, make_cfg())
    assert out is not None
    text, tool, patch = out["parts"]
    assert "REDACTED" in text["text"]
    assert "REDACTED" in tool["input"]["cmd"]
    assert "REDACTED_GITHUB" in tool["output"][0]
    assert "REDACTED" in patch["text"]


def test_clean_message_does_not_redact_other_part_types():
    msg = {"parts": [{"type": "step-start", "text": "api_key=abcdef1234567890abcdef"}]}
    out = clean_message(msg, make_cfg())
    assert out is not None
    assert out["parts"][0]["text"] == "api_key=abcdef1234567890abcdef"


def test_clean_message_redaction_disabled_keeps_secrets():
    msg = {"parts": [{"type": "text", "text": "api_key=abcdef1234567890abcdef"}]}
    out = clean_message(msg, make_cfg(clean={"redact_secrets": False}))
    assert out["parts"][0]["text"] == "api_key=abcdef1234567890abcdef"


def test_clean_message_truncates_only_over_limit():
    at_limit = {"parts": [{"type": "text", "text": "x" * 5}]}
    over_limit = {"parts": [{"type": "text", "text": "y" * 6}]}
    assert clean_message(at_limit, make_cfg(clean={"max_chars_per_message": 5}))[
        "parts"
    ][0]["text"] == "x" * 5
    truncated = clean_message(over_limit, make_cfg(clean={"max_chars_per_message": 5}))[
        "parts"
    ][0]["text"]
    assert truncated == "y" * 5 + "\n...[truncated]"


def test_clean_message_truncates_after_redaction():
    secret = "sk-1234567890abcdefghijklmnopqrstuv"
    msg = {"parts": [{"type": "text", "text": secret + "!" * 50}]}
    out = clean_message(msg, make_cfg(clean={"max_chars_per_message": 20}))
    text = out["parts"][0]["text"]
    assert "REDACTED_OPENAI" in text
    assert text.endswith("\n...[truncated]")
    assert len(text) == 20 + len("\n...[truncated]")


def test_clean_message_zero_max_chars_disables_truncation():
    msg = {"parts": [{"type": "text", "text": "z" * 100}]}
    out = clean_message(msg, make_cfg(clean={"max_chars_per_message": 0}))
    assert out["parts"][0]["text"] == "z" * 100


def test_clean_message_preserves_metadata_without_mutating_input():
    msg = {
        "id": "m1", "role": "user", "agent": "build", "time": 10,
        "parts": [{"type": "text", "text": "api_key=abcdef1234567890abcdef"}],
    }
    snapshot = copy.deepcopy(msg)
    out = clean_message(msg, make_cfg())
    assert out is not msg
    assert {k: v for k, v in out.items() if k != "parts"} == {
        k: v for k, v in snapshot.items() if k != "parts"
    }
    assert msg == snapshot
    assert "REDACTED" in out["parts"][0]["text"]


# ---------------------------------------------------------------------------
# _conv_hash
# ---------------------------------------------------------------------------


def _conv(role="user", text="x", **extra):
    record = {"messages": [{"role": role, "parts": [{"type": "text", "text": text}]}]}
    record.update(extra)
    return record


def test_conv_hash_is_deterministic_and_key_order_independent():
    left = _conv()
    right = {
        "messages": [{"parts": [{"text": "x", "type": "text"}], "role": "user"}],
    }
    assert _conv_hash(left) == _conv_hash(right)
    assert len(_conv_hash(left)) == 64
    int(_conv_hash(left), 16)  # valid hexadecimal digest


def test_conv_hash_ignores_metadata_outside_messages():
    assert _conv_hash(_conv(session_id="s1", title="a")) == _conv_hash(
        _conv(session_id="s2", title="b")
    )


@pytest.mark.parametrize("kwargs", [
    {"role": "assistant"},
    {"text": "y"},
])
def test_conv_hash_changes_with_conversation_content(kwargs):
    assert _conv_hash(_conv()) != _conv_hash(_conv(**kwargs))


def test_conv_hash_changes_with_message_order():
    a = {"messages": [
        {"role": "user", "parts": [{"type": "text", "text": "x"}]},
        {"role": "assistant", "parts": [{"type": "text", "text": "y"}]},
    ]}
    b = {"messages": list(reversed(a["messages"]))}
    assert _conv_hash(a) != _conv_hash(b)


# ---------------------------------------------------------------------------
# _dedup_by_session
# ---------------------------------------------------------------------------


def test_dedup_by_session_empty():
    assert _dedup_by_session([]) == {}


def test_dedup_by_session_keeps_distinct_sessions():
    recs = [
        {"session_id": "a", "messages": [1]},
        {"session_id": "b", "messages": [2]},
    ]
    assert _dedup_by_session(recs) == {"a": recs[0], "b": recs[1]}


def test_dedup_by_session_keeps_record_with_most_messages():
    short = {"session_id": "a", "messages": [1, 2]}
    long = {"session_id": "a", "messages": [1, 2, 3]}
    assert _dedup_by_session([long, short])["a"] is long
    assert _dedup_by_session([short, long])["a"] is long


def test_dedup_by_session_breaks_ties_by_serialized_size():
    small = {"session_id": "a", "messages": [1, 2], "note": "x"}
    large = {"session_id": "a", "messages": [1, 2], "note": "x" * 100}
    assert _dedup_by_session([small, large])["a"] is large
    assert _dedup_by_session([large, small])["a"] is large


def test_dedup_by_session_groups_missing_ids():
    missing_id = {"messages": [1]}
    empty_id = {"session_id": "", "messages": [1, 2]}
    out = _dedup_by_session([missing_id, empty_id])
    assert list(out) == [""]
    assert out[""] is empty_id


def test_dedup_by_session_does_not_mutate_records():
    recs = [
        {"session_id": "a", "messages": [1]},
        {"session_id": "a", "messages": [1, 2]},
    ]
    snapshot = copy.deepcopy(recs)
    _dedup_by_session(recs)
    assert recs == snapshot


# ---------------------------------------------------------------------------
# clean_session
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rec", [None, "text", 42, {}, {"messages": None}, {"messages": "x"}])
def test_clean_session_rejects_invalid_records(rec):
    assert clean_session(rec, make_cfg()) is None


def test_clean_session_rejects_non_config():
    rec = {"messages": [
        {"parts": [{"type": "text", "text": "hi"}]},
        {"parts": [{"type": "text", "text": "yo"}]},
    ]}
    assert clean_session(rec, object()) is None
    assert clean_session(rec, None) is None


def test_clean_session_returns_none_when_fewer_than_two_survive():
    rec = {"messages": [
        {"parts": [{"type": "text", "text": "hi"}]},
        {"parts": [{"type": "step-start"}]},
    ]}
    assert clean_session(rec, make_cfg()) is None


def test_clean_session_keeps_two_clean_messages_and_metadata():
    rec = {
        "session_id": "s", "source": "opencode", "title": "demo",
        "messages": [
            {"id": "m1", "role": "user", "parts": [{"type": "text", "text": "hi"}]},
            {"id": "m2", "role": "assistant", "parts": [
                {"type": "reasoning", "text": "think"},
                {"type": "text", "text": "api_key=abcdef1234567890abcdef"},
            ]},
            {"id": "m3", "role": "assistant", "parts": [{"type": "step-start"}]},
        ],
    }
    out = clean_session(rec, make_cfg())
    assert out is not None
    assert out["session_id"] == "s"
    assert out["source"] == "opencode"
    assert out["title"] == "demo"
    assert [m["id"] for m in out["messages"]] == ["m1", "m2"]
    assert [p["type"] for p in out["messages"][1]["parts"]] == ["text"]
    assert "REDACTED" in out["messages"][1]["parts"][0]["text"]


def test_clean_session_forwards_keep_reasoning_override():
    rec = {"messages": [
        {"parts": [{"type": "text", "text": "hi"}]},
        {"parts": [
            {"type": "reasoning", "text": "think"},
            {"type": "text", "text": "answer"},
        ]},
    ]}
    assert all(
        p["type"] != "reasoning"
        for m in clean_session(rec, make_cfg())["messages"]
        for p in m["parts"]
    )
    kept = clean_session(rec, make_cfg(), keep_reasoning=True)
    assert any(p["type"] == "reasoning" for p in kept["messages"][1]["parts"])


def test_clean_session_does_not_mutate_input():
    rec = {"session_id": "s", "messages": [
        {"parts": [{"type": "text", "text": "hi"}]},
        {"parts": [{"type": "text", "text": "api_key=abcdef1234567890abcdef"}]},
    ]}
    snapshot = copy.deepcopy(rec)
    clean_session(rec, make_cfg())
    assert rec == snapshot


def test_config_is_not_modified_by_cleaning():
    cfg = make_cfg()
    before = copy.deepcopy(cfg.raw)
    assert isinstance(cfg, Config)
    clean_session({"messages": [
        {"parts": [{"type": "text", "text": "hi"}]},
        {"parts": [{"type": "text", "text": "yo"}]},
    ]}, cfg)
    assert cfg.raw == before
