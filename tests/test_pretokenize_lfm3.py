"""Hermetic tests for the LFM3 wiring in pretokenize._load_tokenizer.

The function imports AutoTokenizer lazily and conditionally patches
transformers, so both are stubbed here: no model files or real transformers
machinery are needed to verify the call contract.
"""
from __future__ import annotations

import sys
import types

import pytest

import src.lfm3_support as support
from src.pretokenize import _load_tokenizer

LFM3_NAME = "LiquidAI/LFM3-1.7B"
NON_LFM3_NAME = "Qwen/Qwen2.5-7B-Instruct"


def _stub_transformers(monkeypatch, calls):
    """Install a fake transformers module whose AutoTokenizer records calls."""
    tokenizer = types.SimpleNamespace()

    def from_pretrained(name, **kwargs):
        calls.append(("from_pretrained", name, kwargs))
        return tokenizer

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    return tokenizer


def _record_patch(monkeypatch, calls):
    monkeypatch.setattr(
        support, "patch_transformers_for_lfm3", lambda: calls.append(("patch",))
    )


def _record_template_load(monkeypatch, calls, *, fail=False):
    def load(tok, name, *extra_bases):
        calls.append(("template", tok, name, extra_bases))
        if fail:
            raise FileNotFoundError("chat_template.jinja not found")
        tok.chat_template = "{{ jinja }}"
        return True

    monkeypatch.setattr(support, "load_lfm3_chat_template", load)


def test_lfm3_patches_before_loading_applies_template_and_returns(monkeypatch):
    """LFM3: patch first, load with remote code, then apply chat template."""
    calls = []
    tokenizer = _stub_transformers(monkeypatch, calls)
    _record_patch(monkeypatch, calls)
    _record_template_load(monkeypatch, calls)

    result = _load_tokenizer(LFM3_NAME)

    assert result is tokenizer
    assert result.chat_template == "{{ jinja }}"
    assert calls == [
        ("patch",),
        ("from_pretrained", LFM3_NAME, {"trust_remote_code": True}),
        ("template", tokenizer, LFM3_NAME, ()),
    ]


@pytest.mark.parametrize(
    "model_name", [LFM3_NAME, support.LFM3_MODEL_LOCAL_PATH, "lfm3"]
)
def test_lfm3_name_or_local_path_both_trigger_the_patch(monkeypatch, model_name):
    calls = []
    _stub_transformers(monkeypatch, calls)
    _record_patch(monkeypatch, calls)
    _record_template_load(monkeypatch, calls)

    _load_tokenizer(model_name)

    assert calls[0] == ("patch",)
    assert calls[1] == ("from_pretrained", model_name, {"trust_remote_code": True})


def test_non_lfm3_skips_the_patch(monkeypatch):
    """Non-LFM3 tokenizers must not receive the LFM3 monkey-patches."""
    calls = []
    tokenizer = _stub_transformers(monkeypatch, calls)

    def forbidden_patch():
        pytest.fail("LFM3 patch must not run for a non-LFM3 model")

    monkeypatch.setattr(support, "patch_transformers_for_lfm3", forbidden_patch)
    _record_template_load(monkeypatch, calls)

    result = _load_tokenizer(NON_LFM3_NAME)

    assert result is tokenizer
    assert calls == [
        ("from_pretrained", NON_LFM3_NAME, {"trust_remote_code": True}),
        ("template", tokenizer, NON_LFM3_NAME, ()),
    ]


def test_lfm3_missing_template_fails_closed(monkeypatch):
    """A missing template must propagate instead of returning an unformatted tok."""
    calls = []
    tokenizer = _stub_transformers(monkeypatch, calls)
    _record_patch(monkeypatch, calls)
    _record_template_load(monkeypatch, calls, fail=True)

    with pytest.raises(FileNotFoundError, match="chat_template.jinja"):
        _load_tokenizer(LFM3_NAME)

    assert [call[0] for call in calls] == ["patch", "from_pretrained", "template"]
    assert not hasattr(tokenizer, "chat_template")
