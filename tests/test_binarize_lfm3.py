"""Mocked tests for the LFM3 branch of ``binarize_mix``.

No model downloads or network access: the transformers tokenizer entry point
and the LFM3 patch/template helpers are all mocked. The real ``binarize`` /
``tokenize_example`` path is kept so the tests prove that the chat template
loaded by ``load_lfm3_chat_template`` is the one used to render messages
before tokenization.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.binarize import binarize_mix, load_tokenized

LFM3_MODEL = "LiquidAI/LFM3-1.7B"
OTHER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TEMPLATE = "<|lfm3-chat|>"


class _FakeChatTokenizer:
    """Render and tokenize without model files; record rendered text."""

    def __init__(self):
        self.chat_template: str | None = None
        self.rendered: list[str] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is False
        prefix = self.chat_template or ""
        text = prefix + "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
        self.rendered.append(text)
        return text

    def __call__(self, text, truncation=False, max_length=None):
        assert truncation is True
        ids = [(ord(c) % 97) + 1 for c in text][:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _write_mix(tmp_path: Path, n: int = 1) -> Path:
    path = tmp_path / "mix.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "hi"},
                      {"role": "assistant", "content": "yo"}]}
        for _ in range(n)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _install_template(tokenizer: _FakeChatTokenizer, model_name: str) -> None:
    """Stand-in for load_lfm3_chat_template: pin a template on the tokenizer."""
    assert isinstance(tokenizer, _FakeChatTokenizer)
    assert model_name == LFM3_MODEL
    tokenizer.chat_template = TEMPLATE


def test_binarize_mix_lfm3_applies_patch_and_chat_template(tmp_path: Path):
    """LFM3: patch first, trust remote code, load template, then tokenize."""
    src = _write_mix(tmp_path)
    out = tmp_path / "arrow"
    tok = _FakeChatTokenizer()
    events: list[object] = []

    def from_pretrained(name, **kwargs):
        events.append(("from_pretrained", name, kwargs))
        return tok

    def load_template(tokenizer, model_name):
        events.append("template")
        _install_template(tokenizer, model_name)

    with patch("src.lfm3_support.is_lfm3_model", return_value=True) as is_lfm3, \
         patch("src.lfm3_support.patch_transformers_for_lfm3",
               side_effect=lambda: events.append("patch")), \
         patch("src.lfm3_support.load_lfm3_chat_template",
               side_effect=load_template) as load_tpl, \
         patch("transformers.AutoTokenizer") as at:
        at.from_pretrained.side_effect = from_pretrained
        n = binarize_mix(str(src), str(out), LFM3_MODEL, 128)

    is_lfm3.assert_called_once_with(LFM3_MODEL)
    at.from_pretrained.assert_called_once_with(LFM3_MODEL, trust_remote_code=True)
    load_tpl.assert_called_once_with(tok, LFM3_MODEL)
    assert events == [
        "patch",
        ("from_pretrained", LFM3_MODEL, {"trust_remote_code": True}),
        "template",
    ]

    # The loaded template really rendered the messages, and those rendered
    # characters are what got tokenized into the Arrow dataset.
    assert tok.chat_template == TEMPLATE
    assert tok.rendered == [f"{TEMPLATE}<|user|>hi<|assistant|>yo"]
    assert n == 1
    ds = load_tokenized(str(out))
    assert len(ds) == 1
    assert ds[0]["input_ids"] == [(ord(c) % 97) + 1 for c in tok.rendered[0]]
    assert ds[0]["labels"] == ds[0]["input_ids"]


def test_binarize_mix_non_lfm3_skips_patch_and_template(tmp_path: Path):
    """Non-LFM3 models must not be patched and must not trust remote code."""
    src = _write_mix(tmp_path)
    out = tmp_path / "arrow"
    tok = _FakeChatTokenizer()

    with patch("src.lfm3_support.is_lfm3_model", return_value=False) as is_lfm3, \
         patch("src.lfm3_support.patch_transformers_for_lfm3") as patch_fn, \
         patch("src.lfm3_support.load_lfm3_chat_template") as load_tpl, \
         patch("transformers.AutoTokenizer") as at:
        at.from_pretrained.return_value = tok
        n = binarize_mix(str(src), str(out), OTHER_MODEL, 64)

    is_lfm3.assert_called_once_with(OTHER_MODEL)
    patch_fn.assert_not_called()
    load_tpl.assert_not_called()
    at.from_pretrained.assert_called_once_with(OTHER_MODEL, trust_remote_code=False)
    assert tok.chat_template is None
    assert tok.rendered == ["<|user|>hi<|assistant|>yo"]
    assert n == 1
    assert len(load_tokenized(str(out))) == 1


def test_binarize_mix_lfm3_missing_template_fails_closed(tmp_path: Path):
    """A missing chat_template.jinja must abort before any dataset is saved."""
    src = _write_mix(tmp_path)
    out = tmp_path / "arrow"
    tok = _FakeChatTokenizer()

    with patch("src.lfm3_support.is_lfm3_model", return_value=True), \
         patch("src.lfm3_support.patch_transformers_for_lfm3") as patch_fn, \
         patch("src.lfm3_support.load_lfm3_chat_template",
               side_effect=FileNotFoundError("no template")), \
         patch("transformers.AutoTokenizer") as at:
        at.from_pretrained.return_value = tok
        with pytest.raises(FileNotFoundError, match="no template"):
            binarize_mix(str(src), str(out), LFM3_MODEL, 64)

    patch_fn.assert_called_once_with()
    assert tok.rendered == []
    assert not out.exists()


def test_binarize_mix_missing_source_skips_lfm3_setup(tmp_path: Path):
    missing = str(tmp_path / "missing.jsonl")
    with patch("src.lfm3_support.is_lfm3_model") as is_lfm3, \
         patch("transformers.AutoTokenizer") as at:
        with pytest.raises(FileNotFoundError, match="source mix not found"):
            binarize_mix(missing, str(tmp_path / "arrow"), LFM3_MODEL, 64)
    is_lfm3.assert_not_called()
    at.from_pretrained.assert_not_called()


def test_binarize_mix_empty_source_raises_before_tokenizer(tmp_path: Path):
    src = _write_mix(tmp_path, n=0)
    with patch("src.lfm3_support.is_lfm3_model") as is_lfm3, \
         patch("transformers.AutoTokenizer") as at:
        with pytest.raises(ValueError, match="source mix is empty"):
            binarize_mix(str(src), str(tmp_path / "arrow"), LFM3_MODEL, 64)
    is_lfm3.assert_not_called()
    at.from_pretrained.assert_not_called()
