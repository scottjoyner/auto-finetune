"""Focused tests for src.lfm3_support.get_lfm3_config_overrides.

The overrides are the pinned recipe for running LFM3-1.7B in ~15 GB VRAM:
4K context, bf16 (not 4-bit), and gradient checkpointing. These tests pin the
values, verify callers get an isolated dict they may safely mutate, and check
agreement with the LFM3 rules enforced by ``config_validator.validate``.
"""
from __future__ import annotations

import copy
import json

import pytest

from src.config import Config, _DEFAULTS
from src.config_validator import validate
from src.lfm3_support import LFM3_MODEL_NAME, get_lfm3_config_overrides

EXPECTED_OVERRIDES = {
    "max_seq_length": 4096,
    "per_device_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "load_in_4bit": False,
    "use_gradient_checkpointing": True,
}
INT_KEYS = ("max_seq_length", "per_device_batch_size", "gradient_accumulation_steps")
BOOL_KEYS = ("load_in_4bit", "use_gradient_checkpointing")


def _cfg_with_train(**train_overrides) -> Config:
    raw = copy.deepcopy(_DEFAULTS)
    raw["train"].update(train_overrides)
    return Config(raw=raw)


def test_overrides_are_the_pinned_recipe():
    assert get_lfm3_config_overrides() == EXPECTED_OVERRIDES


def test_overrides_have_exactly_the_expected_keys():
    assert set(get_lfm3_config_overrides()) == set(EXPECTED_OVERRIDES)


def test_each_call_returns_a_fresh_dict():
    first = get_lfm3_config_overrides()
    second = get_lfm3_config_overrides()
    assert first == second
    assert first is not second


def test_caller_mutation_cannot_leak_into_later_calls():
    overrides = get_lfm3_config_overrides()
    original = dict(overrides)

    overrides["max_seq_length"] = 128_000
    overrides["load_in_4bit"] = True
    overrides["use_gradient_checkpointing"] = False
    overrides["extra"] = "not part of the recipe"

    assert get_lfm3_config_overrides() == original


@pytest.mark.parametrize("key", INT_KEYS)
def test_integer_overrides_are_positive_real_ints(key):
    value = get_lfm3_config_overrides()[key]
    # bool is an int subclass and would slip past isinstance(x, int) checks.
    assert type(value) is int
    assert value > 0


@pytest.mark.parametrize("key", BOOL_KEYS)
def test_boolean_overrides_are_real_bools(key):
    assert type(get_lfm3_config_overrides()[key]) is bool


def test_overrides_are_plain_json_data():
    """Overrides are merged/logged as config data: no Path or tensor values."""
    assert json.loads(json.dumps(get_lfm3_config_overrides())) == EXPECTED_OVERRIDES


def test_overrides_satisfy_lfm3_validation_rules():
    cfg = _cfg_with_train(model_name=LFM3_MODEL_NAME, **get_lfm3_config_overrides())
    assert not [issue for issue in validate(cfg) if "LFM3" in issue]


def test_defaults_without_overrides_do_trigger_lfm3_warnings():
    """Control: the validator really enforces what these overrides fix."""
    issues = validate(_cfg_with_train(model_name=LFM3_MODEL_NAME))
    assert any("LFM3 model max_seq_length must be <= 4096" in issue for issue in issues)
    assert any("LFM3 model should set load_in_4bit=False" in issue for issue in issues)
