"""Focused tests for the LFM3 ``load_in_4bit`` warning in config_validator.

``validate()`` reports a *warning* (an issue prefixed with ``Warning:``) when a
config targets LFM3 and does not explicitly disable 4-bit quantization. These
tests pin down exactly when that warning is emitted so a future refactor cannot
silently drop it or start emitting it for non-LFM3 configs.
"""
from __future__ import annotations

import pytest

from src.config import Config
from src.config_validator import validate

LFM3_MODEL = "LiquidAI/LFM3-1.7B"
NON_LFM3_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def _cfg(model_name: str | None, **train_overrides) -> Config:
    train = {"model_name": model_name, "max_seq_length": 2048}
    train.update(train_overrides)
    return Config(raw={"train": train})


def _warnings(issues: list[str]) -> list[str]:
    """Return only the LFM3 load_in_4bit warning issues."""
    return [
        i for i in issues
        if i.startswith("Warning:") and "load_in_4bit" in i
    ]


def test_lfm3_load_in_4bit_true_emits_warning():
    issues = validate(_cfg(LFM3_MODEL, load_in_4bit=True))
    warnings = _warnings(issues)
    assert len(warnings) == 1
    assert "load_in_4bit=False" in warnings[0]
    assert "bf16" in warnings[0]


def test_lfm3_load_in_4bit_missing_defaults_to_true_and_warns():
    # An absent key is treated as the global default (True), so a config that
    # forgets to disable quantization still gets the warning.
    issues = validate(_cfg(LFM3_MODEL))
    assert len(_warnings(issues)) == 1


def test_lfm3_load_in_4bit_false_suppresses_warning():
    issues = validate(_cfg(LFM3_MODEL, load_in_4bit=False))
    assert _warnings(issues) == []


@pytest.mark.parametrize("value", [None, 0, 1, "", "False", [], {}])
def test_lfm3_only_literal_false_suppresses_warning(value):
    # The check is `is not False`: only the literal boolean False silences the
    # warning. Other falsey-looking values are still surfaced as a warning.
    issues = validate(_cfg(LFM3_MODEL, load_in_4bit=value))
    assert len(_warnings(issues)) == 1


@pytest.mark.parametrize("model_name", ["Qwen/Qwen2.5-7B-Instruct",
                                        "LiquidAI/LFM2-1.2B", "", None])
def test_non_lfm3_load_in_4bit_true_does_not_warn(model_name):
    issues = validate(_cfg(model_name, load_in_4bit=True))
    assert _warnings(issues) == []


def test_lfm3_detection_is_case_insensitive():
    issues = validate(_cfg("liquidai/lfm3-1.7b", load_in_4bit=True))
    assert len(_warnings(issues)) == 1


def test_lfm3_warning_does_not_mask_other_issues():
    # Warnings are appended, not short-circuited: an over-long context is
    # reported alongside the 4-bit warning.
    issues = validate(_cfg(LFM3_MODEL, max_seq_length=8192, load_in_4bit=True))
    assert len(_warnings(issues)) == 1
    assert any("max_seq_length" in i and "4096" in i for i in issues)


def test_lfm3_warning_emitted_on_minimal_config():
    # The warning is independent of every other validation failure: this
    # minimal config also trips max_seq_length and sources checks.
    cfg = Config(raw={"train": {"model_name": LFM3_MODEL, "load_in_4bit": True}})
    issues = validate(cfg)
    assert len(_warnings(issues)) == 1
    assert any("max_seq_length" in i for i in issues)
    assert any("No sources configured" in i for i in issues)


def test_load_in_4bit_false_on_non_lfm3_still_no_warning():
    issues = validate(_cfg(NON_LFM3_MODEL, load_in_4bit=False))
    assert _warnings(issues) == []
