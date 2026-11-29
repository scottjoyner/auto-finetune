"""Hermetic tests for the pure helpers in src/audit.py.

``_norm``, ``_train_text``, ``_bench_instruction`` and ``_bench_id`` only
normalize text or pick fields out of in-memory dicts: no filesystem, network,
database or model access is involved. The tests use dict literals only so the
expected behavior is pinned without any external state.
"""
from __future__ import annotations

from src.audit import _bench_id, _bench_instruction, _norm, _train_text


# ── _norm ─────────────────────────────────────────────────────────────────────

def test_norm_empty_and_whitespace_only():
    assert _norm("") == ""
    assert _norm(None) == ""
    assert _norm("   \t\n ") == ""


def test_norm_lowercases_and_collapses_noise():
    assert _norm("Make  a FILE!!  named  Foo.Bar") == "make a file named foo bar"
    assert _norm("A\tB\n\nC---D") == "a b c d"


def test_norm_keeps_alphanumerics_and_separates_on_other_characters():
    assert _norm("Port 8080 /tmp/x.yaml?") == "port 8080 tmp x yaml"
    # Only ASCII alphanumerics survive; other letters act as separators.
    assert _norm("naïve café") == "na ve caf"


# ── _train_text ───────────────────────────────────────────────────────────────

def test_train_text_flattens_messages():
    ex = {"messages": [
        {"role": "user", "content": "Create A File"},
        {"role": "assistant", "content": "Done."},
    ]}
    assert _train_text(ex) == "create a file done"


def test_train_text_flattens_conversations():
    ex = {"conversations": [
        {"from": "human", "value": "First instruction"},
        {"from": "gpt", "value": "Second reply"},
    ]}
    assert _train_text(ex) == "first instruction second reply"


def test_train_text_flattens_instruction_and_output():
    ex = {"instruction": "Write Tests", "output": "OK"}
    assert _train_text(ex) == "write tests ok"


def test_train_text_instruction_without_output():
    assert _train_text({"instruction": "Only Instruction"}) == "only instruction"


def test_train_text_empty_instruction_still_includes_output():
    # The branch is keyed on `is not None`, not truthiness.
    assert _train_text({"instruction": "", "output": "visible"}) == "visible"


def test_train_text_prefers_messages_over_other_schemas():
    ex = {
        "messages": [{"content": "winner"}],
        "conversations": [{"value": "loser conversation"}],
        "instruction": "loser instruction",
        "output": "loser output",
    }
    assert _train_text(ex) == "winner"


def test_train_text_prefers_conversations_over_instruction():
    ex = {
        "conversations": [{"value": "winner conversation"}],
        "instruction": "loser instruction",
        "output": "loser output",
    }
    assert _train_text(ex) == "winner conversation"


def test_train_text_empty_messages_fall_through_to_instruction():
    assert _train_text({"messages": [], "instruction": "fallback"}) == "fallback"


def test_train_text_missing_or_unknown_schema_is_empty():
    assert _train_text({}) == ""
    assert _train_text({"metadata": {"name": "opaque"}}) == ""
    assert _train_text({"messages": [{"role": "user"}]}) == ""


# ── _bench_instruction ────────────────────────────────────────────────────────

def test_bench_instruction_prefers_instruction():
    ex = {
        "instruction": "Primary Instruction",
        "prompt": "Secondary Prompt",
        "messages": [{"content": "Chat Fallback"}],
    }
    assert _bench_instruction(ex) == "primary instruction"


def test_bench_instruction_falls_back_to_prompt():
    assert _bench_instruction({"prompt": "Prompt Only"}) == "prompt only"


def test_bench_instruction_empty_instruction_falls_back_to_prompt():
    # `or` (not `is not None`) drives the fallback here, unlike _train_text.
    ex = {"instruction": "", "prompt": "From Prompt"}
    assert _bench_instruction(ex) == "from prompt"


def test_bench_instruction_flattens_chat_when_no_explicit_field():
    ex = {"messages": [
        {"content": "held out instruction"},
        {"content": "reply"},
    ]}
    assert _bench_instruction(ex) == "held out instruction reply"


def test_bench_instruction_flattens_conversations_when_no_explicit_field():
    ex = {"conversations": [{"value": "held out conversation"}]}
    assert _bench_instruction(ex) == "held out conversation"


def test_bench_instruction_empty_when_nothing_to_flatten():
    assert _bench_instruction({}) == ""
    assert _bench_instruction({"metadata": {"name": "opaque"}}) == ""


# ── _bench_id ─────────────────────────────────────────────────────────────────

def test_bench_id_prefers_task_id():
    assert _bench_id({"task_id": "t-1", "id": "i-1"}, 7) == "t-1"


def test_bench_id_falls_back_to_id():
    assert _bench_id({"id": "i-1"}, 7) == "i-1"


def test_bench_id_falls_back_to_index():
    assert _bench_id({}, 7) == 7
    assert _bench_id({"task_id": None, "id": None}, 0) == 0


def test_bench_id_keeps_empty_string_task_id():
    # Only None triggers a fallback; an empty id is passed through as-is.
    assert _bench_id({"task_id": "", "id": "i-1"}, 7) == ""


def test_bench_id_accepts_numeric_ids():
    assert _bench_id({"task_id": 42}, 7) == 42
