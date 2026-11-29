"""Tests for model export helpers.

These avoid loading real models by mocking the heavy transformers/peft/torch
entry points. They pin the public import surface, dataclass defaults, and
function signatures so accidental breaking changes are caught.
"""
from __future__ import annotations

import inspect
import os
from unittest.mock import MagicMock, patch

import pytest

from src.model_export import (
    ExportResult,
    export_gguf,
    export_merged,
    export_onnx,
    main,
)

# --- import surface ---------------------------------------------------------

def test_import_model_export():
    import src.model_export as me

    assert me.ExportResult is ExportResult
    assert callable(export_merged)
    assert callable(export_gguf)
    assert callable(export_onnx)
    assert callable(main)


# --- ExportResult dataclass -------------------------------------------------

def test_export_result_defaults():
    r = ExportResult(format="merged", output_path="/tmp/out")
    assert r.format == "merged"
    assert r.output_path == "/tmp/out"
    assert r.size_bytes == 0
    assert r.success is False
    assert r.error is None
    assert r.duration_seconds == 0.0


def test_export_result_fields():
    r = ExportResult(
        format="onnx", output_path="/tmp/o", size_bytes=12, success=True,
        error=None, duration_seconds=1.5,
    )
    assert r.success is True
    assert r.size_bytes == 12
    assert r.duration_seconds == 1.5


# --- function signatures ----------------------------------------------------

def test_export_merged_signature():
    sig = inspect.signature(export_merged)
    assert list(sig.parameters) == ["checkpoint_path", "output_path", "base_model"]
    assert sig.parameters["base_model"].default == "Qwen/Qwen2.5-0.5B-Instruct"


def test_export_gguf_signature():
    sig = inspect.signature(export_gguf)
    assert list(sig.parameters) == ["checkpoint_path", "output_path", "quantize"]
    assert sig.parameters["quantize"].default == "q8_0"


def test_export_onnx_signature():
    sig = inspect.signature(export_onnx)
    assert list(sig.parameters) == ["checkpoint_path", "output_path", "base_model"]
    assert sig.parameters["base_model"].default == "Qwen/Qwen2.5-0.5B-Instruct"


def test_main_signature():
    sig = inspect.signature(main)
    assert list(sig.parameters) == ["argv"]
    assert sig.parameters["argv"].default is None


# --- behaviour without model loading ---------------------------------------

def test_export_gguf_no_convert_script(tmp_path):
    out = str(tmp_path / "out.gguf")
    result = export_gguf(str(tmp_path / "ckpt"), out)
    assert result.success is False
    assert result.error == "llama.cpp convert script not found"


def test_export_merged_mocked(tmp_path):
    out = str(tmp_path / "merged")
    with patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm:
        model_mock = MagicMock()
        am.from_pretrained.return_value = model_mock
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        tok_mock = MagicMock()
        at.from_pretrained.return_value = tok_mock

        result = export_merged(str(tmp_path / "ckpt"), out)
    assert result.success is True
    assert result.error is None
    assert result.format == "merged"


def test_export_onnx_mocked(tmp_path):
    out = str(tmp_path / "onnx")
    with patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm, \
         patch("torch.onnx.export") as onnx_export:
        model_mock = MagicMock()
        am.from_pretrained.return_value = model_mock
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        tok_mock = MagicMock()
        at.from_pretrained.return_value = tok_mock
        tok_mock.return_value = {"input_ids": MagicMock()}

        result = export_onnx(str(tmp_path / "ckpt"), out)
    assert result.success is True
    assert result.error is None
    assert result.format == "onnx"
    onnx_export.assert_called_once()


def test_main_merged_mocked(tmp_path):
    out = str(tmp_path / "merged")
    ckpt = str(tmp_path / "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    with patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm:
        model_mock = MagicMock()
        am.from_pretrained.return_value = model_mock
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        tok_mock = MagicMock()
        at.from_pretrained.return_value = tok_mock

        rc = main(["--checkpoint", ckpt, "--output", out, "--format", "merged"])
    assert rc == 0


def test_main_missing_required_args():
    with pytest.raises(SystemExit):
        main([])


# --- LFM3 device_map selection (mocked) -------------------------------------
#
# ``export_merged`` and ``export_onnx`` use ``device_map="auto"`` for LFM3
# models (which need accelerate dispatch for their hybrid layers) and
# ``device_map="cpu"`` otherwise. Pin that decision here without loading real
# weights, touching a GPU, or letting the transformers monkey-patches leak.

LFM3_BASE = "local/LFM3-1.7B"


def test_export_merged_lfm3_uses_auto_device_map(tmp_path):
    out = str(tmp_path / "merged")
    with patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm, \
         patch("src.model_export.is_lfm3_model", return_value=True) as is_lfm3, \
         patch("src.model_export.patch_transformers_for_lfm3") as patch_fn, \
         patch("src.model_export.load_lfm3_chat_template") as template_fn:
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        at.from_pretrained.return_value = MagicMock()

        result = export_merged(str(tmp_path / "ckpt"), out, base_model=LFM3_BASE)

    assert result.success is True
    assert result.error is None
    is_lfm3.assert_called_once_with(LFM3_BASE)
    patch_fn.assert_called_once_with()
    template_fn.assert_called_once()
    kwargs = am.from_pretrained.call_args.kwargs
    assert kwargs["device_map"] == "auto"
    assert kwargs["trust_remote_code"] is True
    assert at.from_pretrained.call_args.kwargs["trust_remote_code"] is True


def test_export_merged_non_lfm3_uses_cpu_device_map(tmp_path):
    out = str(tmp_path / "merged")
    with patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm, \
         patch("src.model_export.is_lfm3_model", return_value=False) as is_lfm3, \
         patch("src.model_export.patch_transformers_for_lfm3") as patch_fn, \
         patch("src.model_export.load_lfm3_chat_template") as template_fn:
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        at.from_pretrained.return_value = MagicMock()

        result = export_merged(str(tmp_path / "ckpt"), out)

    assert result.success is True
    assert result.error is None
    is_lfm3.assert_called_once_with("Qwen/Qwen2.5-0.5B-Instruct")
    patch_fn.assert_not_called()
    template_fn.assert_not_called()
    kwargs = am.from_pretrained.call_args.kwargs
    assert kwargs["device_map"] == "cpu"
    assert kwargs["trust_remote_code"] is False
    assert at.from_pretrained.call_args.kwargs["trust_remote_code"] is False


def test_export_onnx_lfm3_uses_auto_device_map(tmp_path):
    out = str(tmp_path / "onnx")
    with patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm, \
         patch("torch.onnx.export") as onnx_export, \
         patch("src.model_export.is_lfm3_model", return_value=True) as is_lfm3, \
         patch("src.model_export.patch_transformers_for_lfm3") as patch_fn, \
         patch("src.model_export.load_lfm3_chat_template") as template_fn:
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        tok_mock = MagicMock()
        tok_mock.return_value = {"input_ids": MagicMock()}
        at.from_pretrained.return_value = tok_mock

        result = export_onnx(str(tmp_path / "ckpt"), out, base_model=LFM3_BASE)

    assert result.success is True
    assert result.error is None
    is_lfm3.assert_called_once_with(LFM3_BASE)
    patch_fn.assert_called_once_with()
    template_fn.assert_called_once()
    onnx_export.assert_called_once()
    kwargs = am.from_pretrained.call_args.kwargs
    assert kwargs["device_map"] == "auto"
    assert kwargs["trust_remote_code"] is True
    assert at.from_pretrained.call_args.kwargs["trust_remote_code"] is True


def test_export_onnx_non_lfm3_uses_cpu_device_map(tmp_path):
    out = str(tmp_path / "onnx")
    with patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm, \
         patch("torch.onnx.export") as onnx_export, \
         patch("src.model_export.is_lfm3_model", return_value=False) as is_lfm3, \
         patch("src.model_export.patch_transformers_for_lfm3") as patch_fn, \
         patch("src.model_export.load_lfm3_chat_template") as template_fn:
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        tok_mock = MagicMock()
        tok_mock.return_value = {"input_ids": MagicMock()}
        at.from_pretrained.return_value = tok_mock

        result = export_onnx(str(tmp_path / "ckpt"), out)

    assert result.success is True
    assert result.error is None
    is_lfm3.assert_called_once_with("Qwen/Qwen2.5-0.5B-Instruct")
    patch_fn.assert_not_called()
    template_fn.assert_not_called()
    onnx_export.assert_called_once()
    kwargs = am.from_pretrained.call_args.kwargs
    assert kwargs["device_map"] == "cpu"
    assert kwargs["trust_remote_code"] is False
    assert at.from_pretrained.call_args.kwargs["trust_remote_code"] is False
