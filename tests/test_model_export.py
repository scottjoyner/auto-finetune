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


# --- conditional remote-code trust -----------------------------------------

@pytest.mark.parametrize("export_fn", [export_merged, export_onnx])
@pytest.mark.parametrize("lfm3", [False, True])
def test_export_trust_remote_code_is_conditional(export_fn, lfm3, tmp_path):
    """Only LFM3 executes remote code; other bases load with it disabled."""
    base = "LiquidAI/LFM3-1.7B" if lfm3 else "Qwen/Qwen2.5-0.5B-Instruct"
    with patch("src.model_export.is_lfm3_model", return_value=lfm3), \
         patch("src.model_export.patch_transformers_for_lfm3") as patcher, \
         patch("src.model_export.load_lfm3_chat_template") as template, \
         patch("transformers.AutoModelForCausalLM") as am, \
         patch("transformers.AutoTokenizer") as at, \
         patch("peft.PeftModel") as pm, \
         patch("torch.onnx.export") as onnx_export:
        merged = MagicMock()
        merged.merge_and_unload.return_value = merged
        pm.from_pretrained.return_value = merged
        am.from_pretrained.return_value = MagicMock()
        at.from_pretrained.return_value = MagicMock()

        result = export_fn(str(tmp_path / "ckpt"), str(tmp_path / "out"), base)

    assert result.success is True
    assert am.from_pretrained.call_args.kwargs["trust_remote_code"] is lfm3
    assert at.from_pretrained.call_args.kwargs["trust_remote_code"] is lfm3
    assert am.from_pretrained.call_args.kwargs["device_map"] == (
        "auto" if lfm3 else "cpu"
    )
    assert patcher.called is lfm3
    assert template.called is lfm3
    assert onnx_export.called is (export_fn is export_onnx)


def test_export_merged_records_load_error(tmp_path):
    with patch("transformers.AutoModelForCausalLM") as am:
        am.from_pretrained.side_effect = RuntimeError("load blew up")
        result = export_merged(str(tmp_path / "ckpt"), str(tmp_path / "out"))
    assert result.success is False
    assert "load blew up" in result.error
    assert result.duration_seconds >= 0


def test_main_returns_one_on_failed_export(tmp_path):
    with patch("transformers.AutoModelForCausalLM") as am:
        am.from_pretrained.side_effect = RuntimeError("load blew up")
        rc = main(["--checkpoint", str(tmp_path / "ckpt"),
                   "--output", str(tmp_path / "out")])
    assert rc == 1


# --- GGUF failure paths ----------------------------------------------------

def test_export_gguf_no_convert_script_records_duration(tmp_path):
    out = str(tmp_path / "out.gguf")
    with patch("src.model_export.os.path.exists", return_value=False), \
         patch("src.model_export.time.time", side_effect=[5.0, 6.5]):
        result = export_gguf(str(tmp_path / "ckpt"), out)
    assert result.success is False
    assert result.error == "llama.cpp convert script not found"
    assert result.duration_seconds == 1.5


def test_export_gguf_merge_failure_cleans_up(tmp_path):
    out = str(tmp_path / "out.gguf")
    merged = out + ".merged"

    def fake_merge(_checkpoint, merge_dir):
        os.makedirs(merge_dir, exist_ok=True)
        with open(os.path.join(merge_dir, "model.bin"), "wb") as f:
            f.write(b"x" * 16)
        return ExportResult(format="merged", output_path=merge_dir,
                            success=False, error="merge exploded")

    with patch("src.model_export.os.path.exists", return_value=True), \
         patch("src.model_export.export_merged", side_effect=fake_merge), \
         patch("src.model_export.subprocess.run") as run, \
         patch("src.model_export.time.time", side_effect=[1.0, 2.0]):
        result = export_gguf(str(tmp_path / "ckpt"), out)
    assert result.success is False
    assert result.error == "Merge failed: merge exploded"
    assert result.duration_seconds == 1.0
    assert not os.path.exists(merged)
    run.assert_not_called()


def test_export_gguf_conversion_failure_cleans_up(tmp_path):
    out = str(tmp_path / "out.gguf")
    merged = out + ".merged"
    convert = "/usr/local/bin/convert_hf_to_gguf.py"
    stderr = "c" * 600

    def fake_merge(_checkpoint, merge_dir):
        os.makedirs(merge_dir, exist_ok=True)
        return ExportResult(format="merged", output_path=merge_dir, success=True)

    with patch("src.model_export.os.path.exists",
               side_effect=lambda p: p == convert or p == out), \
         patch("src.model_export.export_merged", side_effect=fake_merge), \
         patch("src.model_export.subprocess.run",
               return_value=MagicMock(returncode=1, stderr=stderr)), \
         patch("src.model_export.time.time", side_effect=[3.0, 4.5]):
        result = export_gguf(str(tmp_path / "ckpt"), out)
    assert result.success is False
    assert result.error == stderr[-500:]
    assert result.duration_seconds == 1.5
    assert not os.path.exists(merged)


def test_export_gguf_success_cleans_up_and_counts_bytes(tmp_path):
    out = str(tmp_path / "out.gguf")
    merged = out + ".merged"
    convert = "/usr/local/bin/convert_hf_to_gguf.py"

    def fake_merge(_checkpoint, merge_dir):
        os.makedirs(merge_dir, exist_ok=True)
        return ExportResult(format="merged", output_path=merge_dir, success=True)

    def fake_run(cmd, **_kwargs):
        assert cmd[1] == convert
        assert cmd[2] == merged
        assert cmd[4] == out
        with open(out, "wb") as f:
            f.write(b"abcd")
        return MagicMock(returncode=0, stderr="")

    with patch("src.model_export.os.path.exists",
               side_effect=lambda p: p == convert or p == out), \
         patch("src.model_export.export_merged", side_effect=fake_merge), \
         patch("src.model_export.subprocess.run", side_effect=fake_run), \
         patch("src.model_export.time.time", side_effect=[7.0, 9.0]):
        result = export_gguf(str(tmp_path / "ckpt"), out)
    assert result.success is True
    assert result.format == "gguf-q8_0"
    assert result.size_bytes == 4
    assert result.duration_seconds == 2.0
    assert not os.path.exists(merged)
