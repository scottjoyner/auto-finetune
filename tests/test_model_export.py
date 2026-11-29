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


# --- LFM3 chat template fail-closed -----------------------------------------

def _lfm3_base_without_template(tmp_path, monkeypatch):
    """An LFM3 model dir with no template and no pinned local fallback."""
    import src.lfm3_support as support

    monkeypatch.setattr(
        support, "LFM3_MODEL_LOCAL_PATH", str(tmp_path / "no-pinned-lfm3")
    )
    base = tmp_path / "LFM3-1.7B"
    base.mkdir()
    return str(base)


def test_export_merged_lfm3_missing_template_fails_closed(tmp_path, monkeypatch):
    """No template means no export: never emit a model with a guessed format."""
    base = _lfm3_base_without_template(tmp_path, monkeypatch)
    out = tmp_path / "merged"

    with patch("src.model_export.patch_transformers_for_lfm3") as patch_lfm3, \
         patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm:
        result = export_merged(str(tmp_path / "ckpt"), str(out), base)

    assert result.success is False
    assert result.error is not None
    assert "LFM3 chat_template.jinja not found" in result.error
    assert os.path.join(base, "chat_template.jinja") in result.error
    # Fail before touching the adapter or writing any export artifact.
    pm.from_pretrained.assert_not_called()
    assert list(out.iterdir()) == []
    # LFM3-specific loading still happened on the way to the template check.
    patch_lfm3.assert_called_once_with()
    assert am.from_pretrained.call_args.kwargs["trust_remote_code"] is True
    assert am.from_pretrained.call_args.kwargs["device_map"] == "auto"
    assert at.from_pretrained.call_args.kwargs["trust_remote_code"] is True


def test_export_onnx_lfm3_missing_template_fails_closed(tmp_path, monkeypatch):
    """ONNX export must also stop rather than emit a graph with no template."""
    base = _lfm3_base_without_template(tmp_path, monkeypatch)
    out = tmp_path / "onnx"

    with patch("src.model_export.patch_transformers_for_lfm3"), \
         patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm, \
         patch("torch.onnx.export") as onnx_export:
        class BareTokenizer:
            def __call__(self, *args, **kwargs):
                return {"input_ids": MagicMock()}

        tok = BareTokenizer()
        at.from_pretrained.return_value = tok
        result = export_onnx(str(tmp_path / "ckpt"), str(out), base)

    assert result.success is False
    assert result.error is not None
    assert "LFM3 chat_template.jinja not found" in result.error
    onnx_export.assert_not_called()
    assert am.from_pretrained.call_args.kwargs["trust_remote_code"] is True
    assert at.from_pretrained.call_args.kwargs["trust_remote_code"] is True
    # The template load is the gate: no chat_template was ever assigned.
    assert not hasattr(tok, "chat_template")


def test_export_merged_lfm3_with_template_succeeds(tmp_path, monkeypatch):
    """Positive control: a real template on disk removes the fail-closed gate."""
    import src.lfm3_support as support

    base = tmp_path / "LFM3-1.7B"
    base.mkdir()
    template = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"
    (base / "chat_template.jinja").write_text(template, encoding="utf-8")
    monkeypatch.setattr(support, "LFM3_MODEL_LOCAL_PATH", str(tmp_path / "no-pinned-lfm3"))

    with patch("src.model_export.patch_transformers_for_lfm3"), \
         patch("transformers.AutoModelForCausalLM"), \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm:
        merged_mock = MagicMock()
        pm.from_pretrained.return_value = merged_mock
        merged_mock.merge_and_unload.return_value = merged_mock
        tok_mock = MagicMock()
        at.from_pretrained.return_value = tok_mock

        result = export_merged(str(tmp_path / "ckpt"), str(tmp_path / "merged"), str(base))

    assert result.success is True
    assert result.error is None
    assert tok_mock.chat_template == template
    merged_mock.save_pretrained.assert_called_once()


def test_main_lfm3_missing_template_returns_failure(tmp_path, monkeypatch, capsys):
    """The CLI propagates the fail-closed export as a non-zero exit."""
    base = _lfm3_base_without_template(tmp_path, monkeypatch)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()

    with patch("src.model_export.patch_transformers_for_lfm3"), \
         patch("transformers.AutoModelForCausalLM"), \
         patch("transformers.AutoTokenizer"), \
         patch("peft.PeftModel"):
        rc = main([
            "--checkpoint", str(ckpt),
            "--output", str(tmp_path / "out"),
            "--format", "merged",
            "--base-model", base,
        ])

    assert rc == 1
    assert "LFM3 chat_template.jinja not found" in capsys.readouterr().out
