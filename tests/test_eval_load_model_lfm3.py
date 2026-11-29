"""Mock-based tests for the LFM3 path of eval.load_model_and_tokenizer.

The transformers/peft/torch-model calls are patched, so these pin the LFM3
contract (patches, trust_remote_code, chat template, base resolution) without
downloading or loading a real model.
"""
from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from src.eval import load_model_and_tokenizer

LFM3_BASE = "LiquidAI/LFM3-1.7B"
OTHER_BASE = "Qwen/Qwen2.5-7B-Instruct"


def _make_adapter(tmp_path, base, *, name="adapter", template=None):
    """Create a fake adapter dir, optionally recording a different base."""
    d = tmp_path / name
    d.mkdir()
    (d / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base}) + "\n"
    )
    if template is not None:
        (d / "chat_template.jinja").write_text(template, encoding="utf-8")
    return str(d)


@contextmanager
def _mocked_loading(*, patch_template_loader=True):
    """Patch all heavy entry points; return the mocks for assertions."""
    tok = MagicMock(name="tokenizer")
    tok.pad_token = None
    tok.eos_token = "<|end_of_text|>"
    base_model = MagicMock(name="base-model")
    peft_model = MagicMock(name="peft-model")

    with ExitStack() as stack:
        # Import peft first: its transformers integration can rebind the lazy
        # Auto* attributes, which would undo the patches below.
        pm = stack.enter_context(patch("peft.PeftModel"))
        at = stack.enter_context(patch("transformers.AutoTokenizer"))
        am = stack.enter_context(patch("transformers.AutoModelForCausalLM"))
        patcher = stack.enter_context(
            patch("src.lfm3_support.patch_transformers_for_lfm3")
        )
        loader = None
        if patch_template_loader:
            loader = stack.enter_context(
                patch("src.lfm3_support.load_lfm3_chat_template", return_value=True)
            )
        at.from_pretrained.return_value = tok
        am.from_pretrained.return_value = base_model
        pm.from_pretrained.return_value = peft_model
        yield SimpleNamespace(
            tok=tok, base=base_model, peft=peft_model,
            tokenizer_cls=at, model_cls=am, peft_cls=pm,
            patcher=patcher, loader=loader,
        )


@pytest.mark.parametrize("rocm,dtype", [(False, torch.float16), (True, torch.bfloat16)])
def test_lfm3_base_patches_and_loads_template(rocm, dtype):
    """LFM3 base: patch RoPE, enable trust_remote_code, load the chat template."""
    with _mocked_loading() as m:
        model, tok = load_model_and_tokenizer(LFM3_BASE, LFM3_BASE, rocm=rocm)

    assert model is m.base
    assert tok is m.tok
    m.patcher.assert_called_once_with()
    m.tokenizer_cls.from_pretrained.assert_called_once_with(
        LFM3_BASE, trust_remote_code=True
    )
    # model_path is passed as the primary template source, resolved base as
    # the fallback; swapping these would break adapter-local templates.
    m.loader.assert_called_once_with(m.tok, LFM3_BASE, LFM3_BASE)
    m.model_cls.from_pretrained.assert_called_once_with(
        LFM3_BASE,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map=None,
        trust_remote_code=True,
    )
    m.peft_cls.from_pretrained.assert_not_called()
    m.base.eval.assert_called_once_with()
    assert m.tok.pad_token == m.tok.eos_token


def test_non_lfm3_base_skips_patch_and_template():
    """Non-LFM3 bases must not be patched or given a chat template."""
    with _mocked_loading() as m:
        model, tok = load_model_and_tokenizer(OTHER_BASE, OTHER_BASE)

    assert model is m.base
    assert tok is m.tok
    m.patcher.assert_not_called()
    m.loader.assert_not_called()
    m.tokenizer_cls.from_pretrained.assert_called_once_with(
        OTHER_BASE, trust_remote_code=False
    )
    m.model_cls.from_pretrained.assert_called_once_with(
        OTHER_BASE,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map=None,
        trust_remote_code=False,
    )


def test_lfm3_adapter_recorded_base_wins_and_gets_template(tmp_path):
    """The adapter's recorded LFM3 base drives patching/template/loading."""
    adapter = _make_adapter(tmp_path, LFM3_BASE)
    with _mocked_loading() as m:
        model, tok = load_model_and_tokenizer(adapter, OTHER_BASE)

    assert model is m.peft
    assert tok is m.tok
    m.patcher.assert_called_once_with()
    m.tokenizer_cls.from_pretrained.assert_called_once_with(
        LFM3_BASE, trust_remote_code=True
    )
    m.loader.assert_called_once_with(m.tok, adapter, LFM3_BASE)
    m.model_cls.from_pretrained.assert_called_once_with(
        LFM3_BASE,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map=None,
        trust_remote_code=True,
    )
    m.peft_cls.from_pretrained.assert_called_once_with(m.base, adapter)
    m.peft.eval.assert_called_once_with()


def test_non_lfm3_recorded_base_wins_over_lfm3_argument(tmp_path):
    """A non-LFM3 recorded base suppresses LFM3 handling even if asked for LFM3."""
    adapter = _make_adapter(tmp_path, OTHER_BASE)
    with _mocked_loading() as m:
        model, tok = load_model_and_tokenizer(adapter, LFM3_BASE)

    assert model is m.peft
    m.patcher.assert_not_called()
    m.loader.assert_not_called()
    m.tokenizer_cls.from_pretrained.assert_called_once_with(
        OTHER_BASE, trust_remote_code=False
    )
    m.model_cls.from_pretrained.assert_called_once_with(
        OTHER_BASE,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map=None,
        trust_remote_code=False,
    )


def test_adapter_local_lfm3_template_is_applied(tmp_path, monkeypatch):
    """Real template helper: an adapter-local chat_template.jinja wins."""
    monkeypatch.setattr(
        "src.lfm3_support.LFM3_MODEL_LOCAL_PATH", str(tmp_path / "missing-local")
    )
    adapter = _make_adapter(tmp_path, LFM3_BASE, name="LFM3-1.7B-lora",
                            template="ADAPTER TEMPLATE")
    with _mocked_loading(patch_template_loader=False) as m:
        load_model_and_tokenizer(adapter, OTHER_BASE)

    assert m.tok.chat_template == "ADAPTER TEMPLATE"


def test_lfm3_template_falls_back_to_resolved_base(tmp_path, monkeypatch):
    """Real template helper: with no local/base template, the pinned base is used."""
    monkeypatch.setattr(
        "src.lfm3_support.LFM3_MODEL_LOCAL_PATH", str(tmp_path / "missing-local")
    )
    base_dir = tmp_path / "LFM3-1.7B-base"
    base_dir.mkdir()
    (base_dir / "chat_template.jinja").write_text("BASE TEMPLATE", encoding="utf-8")
    adapter = _make_adapter(tmp_path, str(base_dir), name="LFM3-1.7B-lora")
    with _mocked_loading(patch_template_loader=False) as m:
        load_model_and_tokenizer(adapter, OTHER_BASE)

    m.tokenizer_cls.from_pretrained.assert_called_once_with(
        str(base_dir), trust_remote_code=True
    )
    assert m.tok.chat_template == "BASE TEMPLATE"


def test_lfm3_missing_template_fails_closed(tmp_path, monkeypatch):
    """No inline fallback: missing chat_template.jinja must raise."""
    monkeypatch.setattr(
        "src.lfm3_support.LFM3_MODEL_LOCAL_PATH", str(tmp_path / "missing-local")
    )
    adapter = _make_adapter(tmp_path, LFM3_BASE, name="LFM3-1.7B-lora")
    with _mocked_loading(patch_template_loader=False):
        with pytest.raises(FileNotFoundError, match="chat_template.jinja not found"):
            load_model_and_tokenizer(adapter, OTHER_BASE)
