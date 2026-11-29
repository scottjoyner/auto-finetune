"""Edge-case tests for LFM3 detection in config validation.

Covers weird model-name values (odd casing, substring placement, path-like
strings, wrong types) and the LFM3-specific validation rules when the surrounding
config values are themselves unusual.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Config
from src.config_validator import is_lfm3_config, validate
from src.lfm3_support import is_lfm3_model

LFM3_MODEL = "LiquidAI/LFM3-1.7B"


def _cfg(model_name, **train_overrides) -> Config:
    return Config(raw={"train": {"model_name": model_name, **train_overrides}})


def _lfm3_issues(issues: list[str]) -> list[str]:
    return [i for i in issues if "LFM3 model max_seq_length" in i]


class TestWeirdModelNameStrings:
    @pytest.mark.parametrize(
        "name",
        [
            "LFM3",
            "lfm3",
            "LfM3",
            "LFM3-1.7B",
            "LiquidAI/LFM3-1.7B-GGUF",
            "/models/lfm3-1.7b/adapter",
            "not-lfm3-but-qwen",
            "qwen-LFM3-merged",
            "  LFM3  ",
            "lfm3\n",
        ],
    )
    def test_lfm3_substring_is_detected_anywhere_case_insensitively(self, name):
        assert is_lfm3_model(name) is True
        assert is_lfm3_config(_cfg(name)) is True

    @pytest.mark.parametrize(
        "name",
        [
            None,
            "",
            "   ",
            "\t\n",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "LFM",
            "lfm_3",
            "lfm-3",
            "ＬＦＭ３-1.7B",  # fullwidth letters are not ASCII "lfm3"
            "lfm３-1.7B",  # fullwidth digit is not ASCII "3"
        ],
    )
    def test_non_lfm3_names_fail_closed(self, name):
        assert is_lfm3_model(name) is False
        assert is_lfm3_config(_cfg(name)) is False


class TestWeirdModelNameTypes:
    @pytest.mark.parametrize(
        "weird",
        [
            0,
            1,
            -1,
            3.14,
            True,
            False,
            [],
            ["LFM3"],
            {},
            {"model_name": "LFM3"},
            b"LFM3",
            object(),
        ],
    )
    def test_detection_never_crashes_and_fails_closed(self, weird):
        assert is_lfm3_model(weird) is False
        assert is_lfm3_config(_cfg(weird)) is False

    @pytest.mark.parametrize(
        "path,expected",
        [
            (Path("/models/LFM3-1.7B"), True),
            (Path("/models/qwen"), False),
        ],
    )
    def test_pathlike_names(self, path, expected):
        assert is_lfm3_model(path) is expected
        assert is_lfm3_config(_cfg(path)) is expected

    def test_validate_does_not_crash_on_weird_model_name(self):
        cfg = _cfg(1, max_seq_length=8192, load_in_4bit=False)
        issues = validate(cfg)
        assert _lfm3_issues(issues) == []

    def test_validate_does_not_apply_lfm3_rules_to_list_model_name(self):
        cfg = _cfg(["LFM3"], max_seq_length=8192, load_in_4bit=True)
        issues = validate(cfg)
        assert _lfm3_issues(issues) == []
        assert not any(i.startswith("Warning:") for i in issues)


class TestWeirdConfigShapes:
    def test_attribute_only_object_with_weird_model_name(self):
        class Bare:
            def __init__(self, value):
                self.model_name = value

        assert is_lfm3_config(Bare(LFM3_MODEL)) is True
        assert is_lfm3_config(Bare(123)) is False
        assert is_lfm3_config(Bare(["LFM3"])) is False

    def test_mapping_fallback_with_weird_train_section(self):
        class SectionOnly:
            def __init__(self, section):
                self.section = section

            def get(self, *keys, default=None):
                if len(keys) == 2:
                    return None
                return self.section

        assert is_lfm3_config(SectionOnly({"model_name": LFM3_MODEL})) is True
        assert is_lfm3_config(SectionOnly(["LFM3"])) is False
        assert is_lfm3_config(SectionOnly(None)) is False

    def test_get_raising_on_every_lookup_fails_closed(self):
        class BrokenGet:
            def get(self, *keys, default=None):
                raise RuntimeError("mapping unavailable")

        assert is_lfm3_config(BrokenGet()) is False


class TestLfm3ValidationWithWeirdValues:
    @pytest.mark.parametrize("max_seq", [None, "8192", 8192.0, 0, -1])
    def test_invalid_max_seq_reported_without_lfm3_limit_issue(self, max_seq):
        cfg = _cfg(LFM3_MODEL, max_seq_length=max_seq, load_in_4bit=False)
        issues = validate(cfg)
        assert any("Invalid max_seq_length" in i for i in issues)
        assert _lfm3_issues(issues) == []

    def test_bool_max_seq_is_not_treated_as_over_limit(self):
        # bool is an int subclass in Python; True == 1, which is in range.
        cfg = _cfg(LFM3_MODEL, max_seq_length=True, load_in_4bit=False)
        assert not any("max_seq_length" in i for i in validate(cfg))

    @pytest.mark.parametrize("max_seq", [4096, 4097])
    def test_max_seq_limit_boundary(self, max_seq):
        cfg = _cfg(LFM3_MODEL, max_seq_length=max_seq, load_in_4bit=False)
        assert bool(_lfm3_issues(validate(cfg))) is (max_seq > 4096)

    @pytest.mark.parametrize("value", [None, 0, 1, "false", [], {}])
    def test_4bit_warning_for_any_value_other_than_exact_false(self, value):
        cfg = _cfg(LFM3_MODEL, max_seq_length=4096, load_in_4bit=value)
        issues = validate(cfg)
        assert any(i.startswith("Warning:") and "load_in_4bit" in i for i in issues)

    def test_no_4bit_warning_when_exactly_false(self):
        cfg = _cfg(LFM3_MODEL, max_seq_length=4096, load_in_4bit=False)
        assert not any("load_in_4bit" in i for i in validate(cfg))
