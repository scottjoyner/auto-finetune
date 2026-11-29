"""Mocked tests for LocalDriver's LFM3 patch + chat-template wiring.

No model weights or transformers machinery are touched: torch/transformers are
replaced in sys.modules and the src.lfm3_support helpers are spies. These tests
pin the contract that made bench runs of LFM3 possible (patch before tokenizer,
trust_remote_code only for LFM3, template loaded from the checkpoint) so a
refactor cannot silently drop it again.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

import src.lfm3_support as lfm3_support
from src.bench import LocalDriver, OptimizedDriver
from src.lfm3_support import load_lfm3_chat_template as real_load_lfm3_chat_template

LFM3_PATH = "/models/LFM3-1.7B"
PLAIN_PATH = "/models/Qwen2.5-0.5B-Instruct"
TEMPLATE = "LFM3-JINJA-TEMPLATE"


class _FakeIds:
    """Minimal tensor stand-in: shape + device + .to()."""

    def __init__(self) -> None:
        self.shape = (1, 3)
        self.device = "cpu"
        self.to_calls: list[str] = []

    def to(self, device: str) -> "_FakeIds":
        self.to_calls.append(device)
        self.device = device
        return self


class _FakeTokenizer:
    pad_token_id = 7
    unk_token_id = 99

    def __init__(self) -> None:
        self.chat_template = None
        self.apply_calls: list[tuple] = []
        self.call_calls: list[tuple] = []
        self.decode_calls: list[tuple] = []
        self.ids = _FakeIds()

    def apply_chat_template(self, messages, **kwargs):
        self.apply_calls.append((messages, kwargs))
        # Visible proof that a loaded template reached generation: the fake
        # "rendered" prompt embeds whatever chat_template is currently set.
        return f"PROMPT[{self.chat_template}]"

    def __call__(self, prompt, **kwargs):
        self.call_calls.append((prompt, kwargs))
        return SimpleNamespace(input_ids=self.ids)

    def decode(self, tokens, **kwargs):
        self.decode_calls.append((tokens, kwargs))
        return "decoded-answer"

    def convert_tokens_to_ids(self, token: str) -> int:
        return 42


class _FakeModel:
    def __init__(self) -> None:
        self.device = "cpu"
        self.to_calls: list[str] = []
        self.generate_calls: list[tuple] = []

    def to(self, device: str) -> "_FakeModel":
        self.to_calls.append(device)
        self.device = device
        return self

    def generate(self, ids, **kwargs):
        self.generate_calls.append((ids, kwargs))
        # out[0][ids.shape[1]:] -> only the two "new" tokens
        return [[101, 102, 103, 201, 202]]


@pytest.fixture
def hf(monkeypatch):
    """Install fake HF modules + LFM3 helper spies; return handles to them."""
    tok = _FakeTokenizer()
    model = _FakeModel()
    tok_factory = Mock(return_value=tok)
    model_factory = Mock(return_value=model)

    fake_torch = ModuleType("torch")
    fake_torch.bfloat16 = "<bfloat16>"  # sentinel, no real torch needed
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=tok_factory)
    fake_transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=model_factory)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    def _apply_template(tokenizer, model_name, *extra_bases):
        tokenizer.chat_template = TEMPLATE
        return True

    is_lfm3 = Mock(side_effect=lambda name: "lfm3" in str(name).lower())
    patch = Mock()
    load_template = Mock(side_effect=_apply_template)
    monkeypatch.setattr(lfm3_support, "is_lfm3_model", is_lfm3)
    monkeypatch.setattr(lfm3_support, "patch_transformers_for_lfm3", patch)
    monkeypatch.setattr(lfm3_support, "load_lfm3_chat_template", load_template)

    return SimpleNamespace(
        tok=tok, model=model, tok_factory=tok_factory, model_factory=model_factory,
        torch=fake_torch, is_lfm3=is_lfm3, patch=patch, load_template=load_template,
    )


def test_lfm3_load_patches_then_applies_chat_template(hf) -> None:
    driver = LocalDriver(LFM3_PATH)

    driver._load()

    hf.is_lfm3.assert_called_once_with(LFM3_PATH)
    hf.patch.assert_called_once_with()
    hf.tok_factory.assert_called_once_with(LFM3_PATH, trust_remote_code=True)
    hf.load_template.assert_called_once_with(hf.tok, LFM3_PATH)
    assert hf.tok.chat_template == TEMPLATE
    hf.model_factory.assert_called_once_with(
        LFM3_PATH, torch_dtype="auto", device_map="cpu", trust_remote_code=True,
    )
    assert driver._tok is hf.tok and driver._model is hf.model


def test_non_lfm3_skips_patch_template_and_remote_code(hf) -> None:
    driver = LocalDriver(PLAIN_PATH)

    driver._load()

    hf.is_lfm3.assert_called_once_with(PLAIN_PATH)
    hf.patch.assert_not_called()
    hf.load_template.assert_not_called()
    hf.tok_factory.assert_called_once_with(PLAIN_PATH, trust_remote_code=False)
    hf.model_factory.assert_called_once_with(
        PLAIN_PATH, torch_dtype="auto", device_map="cpu", trust_remote_code=False,
    )


def test_rocm_lfm3_loads_bf16_on_cuda_with_remote_code(hf) -> None:
    driver = LocalDriver(LFM3_PATH, rocm=True)

    driver._load()

    hf.patch.assert_called_once_with()
    hf.load_template.assert_called_once_with(hf.tok, LFM3_PATH)
    hf.model_factory.assert_called_once_with(
        LFM3_PATH,
        torch_dtype=hf.torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    )
    assert hf.model.to_calls == ["cuda"]
    assert hf.model.device == "cuda"


def test_load_is_idempotent(hf) -> None:
    driver = LocalDriver(LFM3_PATH)

    driver._load()
    driver._load()

    hf.tok_factory.assert_called_once()
    hf.model_factory.assert_called_once()
    hf.patch.assert_called_once()
    hf.load_template.assert_called_once()


def test_generate_uses_loaded_template_and_decodes_only_new_tokens(hf) -> None:
    driver = LocalDriver(LFM3_PATH)
    driver._load()
    messages = [{"role": "user", "content": "hello"}]

    text = driver.generate(messages, max_new_tokens=17)

    assert hf.tok.apply_calls == [
        (messages, {"tokenize": False, "add_generation_prompt": True}),
    ]
    # The prompt was rendered from the template LocalDriver just loaded.
    assert hf.tok.call_calls == [(f"PROMPT[{TEMPLATE}]", {"return_tensors": "pt"})]
    assert hf.tok.ids.to_calls == ["cpu"]
    assert hf.model.generate_calls == [(
        hf.tok.ids,
        {"max_new_tokens": 17, "do_sample": False, "pad_token_id": 7},
    )]
    assert hf.tok.decode_calls == [([201, 202], {"skip_special_tokens": False})]
    assert text == "decoded-answer"


def test_real_chat_template_file_is_applied_through_driver(monkeypatch, tmp_path, hf) -> None:
    """With the real helper, LocalDriver must read chat_template.jinja itself."""
    model_dir = tmp_path / "LFM3-1.7B"
    model_dir.mkdir()
    template_text = "REAL-LFM3-JINJA"
    (model_dir / "chat_template.jinja").write_text(template_text, encoding="utf-8")
    # Undo the fixture's spy so the real, file-reading helper runs.
    monkeypatch.setattr(lfm3_support, "load_lfm3_chat_template",
                        real_load_lfm3_chat_template)

    driver = LocalDriver(str(model_dir))
    driver._load()
    assert hf.tok.chat_template == template_text

    driver.generate([{"role": "user", "content": "hi"}])
    assert hf.tok.call_calls[0][0] == f"PROMPT[{template_text}]"


def test_missing_template_fails_closed(monkeypatch, tmp_path, hf) -> None:
    """A missing chat template must raise, not fall back to an inline template."""
    model_dir = tmp_path / "LFM3-1.7B"
    model_dir.mkdir()  # no chat_template.jinja here
    monkeypatch.setattr(lfm3_support, "load_lfm3_chat_template",
                        real_load_lfm3_chat_template)
    monkeypatch.setattr(lfm3_support, "LFM3_MODEL_LOCAL_PATH",
                        str(tmp_path / "missing-lfm3"))

    with pytest.raises(FileNotFoundError, match="chat_template.jinja"):
        LocalDriver(str(model_dir))._load()
    hf.patch.assert_called_once_with()  # patch still applied before the failure


def test_optimized_driver_inherits_lfm3_load(hf) -> None:
    """The subagent driver shares LocalDriver._load, so it gets the same wiring."""
    driver = OptimizedDriver(LFM3_PATH, variant="finetune")

    driver.generate([{"role": "user", "content": "hello"}])

    hf.patch.assert_called_once_with()
    hf.load_template.assert_called_once_with(hf.tok, LFM3_PATH)
    hf.tok_factory.assert_called_once_with(LFM3_PATH, trust_remote_code=True)
    assert hf.tok.chat_template == TEMPLATE
