"""Merge only trusts remote code for bases known to ship custom modeling files.

The merge hook runs unattended: trusting remote code for every base was both an
unnecessary execution of third-party code and a regression against the rest of
the pipeline (which trusts only LFM3). These tests pin the opt-in behaviour
without loading a real model or touching the network.
"""
from __future__ import annotations

import sys
import types

import pytest

from src import lfm3_support
from src import merge as M


@pytest.fixture
def merge_calls(monkeypatch):
    """Stub the heavy model stack and preflight; record from_pretrained kwargs."""
    monkeypatch.setattr(M, "preflight_merge", lambda: None)
    patched = []
    monkeypatch.setattr(lfm3_support, "patch_transformers_for_lfm3",
                        lambda: patched.append(True))
    calls = {"model": [], "tokenizer": [], "patched": patched}

    class StubModel:
        def merge_and_unload(self):
            return self

        def save_pretrained(self, path):
            calls["saved"] = path

    class StubTokenizer:
        def save_pretrained(self, path):
            calls["saved"] = path

    def model_from_pretrained(name, **kwargs):
        calls["model"].append((name, kwargs))
        return StubModel()

    def tokenizer_from_pretrained(name, **kwargs):
        calls["tokenizer"].append((name, kwargs))
        return StubTokenizer()

    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.float16 = "fp16"
    torch.version = types.SimpleNamespace(hip=None)
    peft = types.ModuleType("peft")
    peft.PeftModel = types.SimpleNamespace(
        from_pretrained=lambda base, adapter: StubModel())
    tf = types.ModuleType("transformers")
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_from_pretrained)
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=tokenizer_from_pretrained)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    return calls


@pytest.mark.parametrize("base", [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "/models/Qwen3-8B",
])
def test_standard_base_does_not_trust_remote_code(merge_calls, tmp_path, base):
    out = str(tmp_path / "merged")
    assert M.merge_adapter("adapter", base, out) == out
    for key in ("model", "tokenizer"):
        name, kwargs = merge_calls[key][0]
        assert name == base
        assert kwargs["trust_remote_code"] is False
    assert merge_calls["patched"] == []
    assert merge_calls["saved"] == out


@pytest.mark.parametrize("base", [
    "LiquidAI/LFM3-1.7B",
    "/models/K2-Horizon",
    "k2_horizon-adapter-base",
    "MiniCPM5-2B",
])
def test_custom_code_base_trusts_remote_code(merge_calls, tmp_path, base):
    M.merge_adapter("adapter", base, str(tmp_path / "merged"))
    for key in ("model", "tokenizer"):
        assert merge_calls[key][0][1]["trust_remote_code"] is True
    # Only LFM3 needs the transformers rope monkey-patches.
    assert bool(merge_calls["patched"]) == ("lfm3" in base.lower())


def test_lfm3_gets_auto_device_map_and_bf16_on_rocm(merge_calls, tmp_path):
    M.merge_adapter("adapter", "LiquidAI/LFM3-1.7B", str(tmp_path / "merged"), rocm=True)
    kwargs = merge_calls["model"][0][1]
    assert kwargs["device_map"] == "auto"
    assert kwargs["torch_dtype"] == "bf16"
    assert kwargs["attn_implementation"] == "sdpa"


def test_standard_base_stays_on_fp16_without_device_map(merge_calls, tmp_path):
    M.merge_adapter("adapter", "Qwen/Qwen2.5-0.5B-Instruct", str(tmp_path / "merged"))
    kwargs = merge_calls["model"][0][1]
    assert kwargs["device_map"] is None
    assert kwargs["torch_dtype"] == "fp16"


def test_needs_remote_code_fails_closed_on_unknown_or_empty():
    assert M.needs_remote_code("") is False
    assert M.needs_remote_code(None) is False
    assert M.needs_remote_code("some-unlisted-custom-base") is False
