"""merge_adapter LFM3 device-map behavior, with all model loads mocked.

LFM3's hybrid conv/attention model is loaded with ``device_map="auto"`` so it
can be spread over available devices; every other base keeps ``device_map=None``
(CPU), which is what makes merging safe next to a GPU training run. These tests
pin that branch without importing real torch / peft / transformers or
consulting host memory.
"""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

from src import lfm3_support as support
from src import merge as M

LFM3_BASES = [
    "LiquidAI/LFM3-1.7B",
    "lfm3",
    "/media/scott/data/finetune-staging/models/LFM3-1.7B",
]
NON_LFM3_BASES = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "base",
    "LiquidAI/LFM2-1.7B",  # LFM2 is a different architecture, not LFM3
]


@pytest.fixture
def merge_mocks(monkeypatch, tmp_path):
    """Stub heavy imports + preflight; return (out_dir, mocks)."""
    # These tests are about the device_map branch, not the memory guard.
    monkeypatch.setattr(M, "preflight_merge", lambda: None)

    torch_stub = types.ModuleType("torch")
    torch_stub.bfloat16 = "bf16"
    torch_stub.float16 = "fp16"
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    peft_stub = types.ModuleType("peft")
    peft_stub.PeftModel = MagicMock(name="PeftModel")
    monkeypatch.setitem(sys.modules, "peft", peft_stub)

    tf_stub = types.ModuleType("transformers")
    tf_stub.AutoModelForCausalLM = MagicMock(name="AutoModelForCausalLM")
    tf_stub.AutoTokenizer = MagicMock(name="AutoTokenizer")
    monkeypatch.setitem(sys.modules, "transformers", tf_stub)

    # Keep the real is_lfm3_model (so detection is genuinely exercised) but
    # avoid running the real monkey-patches against a stubbed transformers.
    patch_lfm3 = MagicMock(name="patch_transformers_for_lfm3")
    monkeypatch.setattr(support, "patch_transformers_for_lfm3", patch_lfm3)

    return tmp_path / "merged", types.SimpleNamespace(
        tf=tf_stub, peft=peft_stub, patch=patch_lfm3,
    )


@pytest.mark.parametrize("base", LFM3_BASES)
def test_lfm3_base_uses_auto_device_map(merge_mocks, base):
    out, mocks = merge_mocks

    assert M.merge_adapter("adapter", base, str(out)) == str(out)

    call = mocks.tf.AutoModelForCausalLM.from_pretrained.call_args
    assert call.args[0] == base
    assert call.kwargs["device_map"] == "auto"
    mocks.patch.assert_called_once_with()
    assert out.is_dir()


@pytest.mark.parametrize("base", NON_LFM3_BASES)
def test_non_lfm3_base_keeps_device_map_none(merge_mocks, base):
    out, mocks = merge_mocks

    M.merge_adapter("adapter", base, str(out))

    call = mocks.tf.AutoModelForCausalLM.from_pretrained.call_args
    assert call.args[0] == base
    assert call.kwargs["device_map"] is None
    mocks.patch.assert_not_called()


@pytest.mark.parametrize("rocm, expected_dtype", [
    (False, "fp16"),
    (True, "bf16"),
])
def test_lfm3_device_map_is_independent_of_dtype(merge_mocks, rocm, expected_dtype):
    """ROCm changes the dtype, never the device_map (or the other load flags)."""
    out, mocks = merge_mocks

    M.merge_adapter("adapter", "LiquidAI/LFM3-1.7B", str(out), rocm=rocm)

    kwargs = mocks.tf.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    assert kwargs["device_map"] == "auto"
    assert kwargs["torch_dtype"] == expected_dtype
    assert kwargs["attn_implementation"] == "sdpa"
    assert kwargs["trust_remote_code"] is True
