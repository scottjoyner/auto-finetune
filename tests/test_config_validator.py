"""Tests for config_validator.is_lfm3_config and LFM3 max_seq validation."""
from __future__ import annotations

import pytest

from src.config import Config
from src.config_validator import is_lfm3_config, validate

LFM3_MODEL = "LiquidAI/LFM3-1.7B"
OTHER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _lfm3_max_seq_issues(issues: list[str]) -> list[str]:
    """Return only the LFM3-specific max_seq_length issues."""
    return [
        i for i in issues
        if "LFM3 model max_seq_length must be" in i
    ]


class TestIsLfm3Config:
    def test_config_object_with_lfm3_model(self):
        cfg = Config(raw={"train": {"model_name": LFM3_MODEL}})
        assert is_lfm3_config(cfg) is True

    def test_config_object_with_non_lfm3_model(self):
        cfg = Config(raw={"train": {"model_name": OTHER_MODEL}})
        assert is_lfm3_config(cfg) is False

    def test_config_object_without_model_name(self):
        cfg = Config(raw={"train": {"max_seq_length": 2048}})
        assert is_lfm3_config(cfg) is False

    def test_plain_dict_with_lfm3_model(self):
        assert is_lfm3_config({"train": {"model_name": LFM3_MODEL}}) is True

    def test_plain_dict_with_non_lfm3_model(self):
        assert is_lfm3_config({"train": {"model_name": OTHER_MODEL}}) is False

    @pytest.mark.parametrize(
        "cfg",
        [
            {},
            {"train": {}},
            {"train": None},
            {"train": "not-a-dict"},
        ],
    )
    def test_plain_dict_without_usable_train_section(self, cfg):
        assert is_lfm3_config(cfg) is False

    def test_matching_is_case_insensitive(self):
        cfg = Config(raw={"train": {"model_name": "liquidai/lfm3-1.7b"}})
        assert is_lfm3_config(cfg) is True

    def test_object_with_model_name_attribute(self):
        class Bare:
            model_name = LFM3_MODEL

        class BareOther:
            model_name = OTHER_MODEL

        assert is_lfm3_config(Bare()) is True
        assert is_lfm3_config(BareOther()) is False

    def test_falls_back_when_nested_get_raises(self):
        class FlakyGet:
            def get(self, *keys, default=None):
                if len(keys) == 2:
                    raise RuntimeError("nested lookup unavailable")
                return {"model_name": LFM3_MODEL}

        assert is_lfm3_config(FlakyGet()) is True

    def test_falls_back_to_train_section_when_nested_get_returns_none(self):
        class SectionOnly:
            def get(self, *keys, default=None):
                if len(keys) == 2:
                    return None
                return {"model_name": LFM3_MODEL}

        assert is_lfm3_config(SectionOnly()) is True


class TestLfm3MaxSeqValidation:
    def _cfg(self, model_name: str, max_seq_length, load_in_4bit: bool = False) -> Config:
        return Config(raw={
            "train": {
                "model_name": model_name,
                "max_seq_length": max_seq_length,
                "load_in_4bit": load_in_4bit,
            }
        })

    @pytest.mark.parametrize("max_seq", [4097, 8192, 32768])
    def test_lfm3_above_limit_is_reported(self, max_seq):
        issues = validate(self._cfg(LFM3_MODEL, max_seq))
        flagged = _lfm3_max_seq_issues(issues)
        assert len(flagged) == 1
        assert "4096" in flagged[0]
        assert str(max_seq) in flagged[0]

    @pytest.mark.parametrize("max_seq", [1, 2048, 4095, 4096])
    def test_lfm3_at_or_below_limit_is_not_reported(self, max_seq):
        issues = validate(self._cfg(LFM3_MODEL, max_seq))
        assert _lfm3_max_seq_issues(issues) == []

    def test_non_lfm3_model_is_not_subject_to_limit(self):
        issues = validate(self._cfg(OTHER_MODEL, 8192))
        assert _lfm3_max_seq_issues(issues) == []

    def test_missing_model_name_is_not_subject_to_limit(self):
        cfg = Config(raw={"train": {"max_seq_length": 8192, "load_in_4bit": False}})
        issues = validate(cfg)
        assert _lfm3_max_seq_issues(issues) == []
        assert any("Missing train.model_name" in i for i in issues)

    @pytest.mark.parametrize("max_seq", [None, "8192", 0, -1])
    def test_invalid_max_seq_is_reported_without_lfm3_limit_issue(self, max_seq):
        issues = validate(self._cfg(LFM3_MODEL, max_seq))
        assert any("Invalid max_seq_length" in i for i in issues)
        assert _lfm3_max_seq_issues(issues) == []
