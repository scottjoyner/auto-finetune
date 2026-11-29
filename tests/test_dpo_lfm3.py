"""Mocked DPO coverage for the LFM3 patch + chat-template wiring.

All heavy imports (transformers / peft / trl / datasets) are faked through
``sys.modules`` and the LFM3 helpers are patched, so these tests need no GPU,
tokenizer, or model files. They pin that ``train_dpo``:

  * detects LFM3 and applies the RoPE transformers patch before tokenizer load;
  * passes ``trust_remote_code=is_lfm3`` to the tokenizer and model loads;
  * loads the pinned ``chat_template.jinja`` onto the tokenizer before rendering;
  * fails closed when that template is missing; and
  * renders prompt/chosen/rejected with the loaded template and drives
    ``DPOTrainer.train()`` / ``save_model()`` on the non-dry-run path.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from src.config import Config
from src.dpo import load_dpo_dataset, train_dpo

LFM3 = "LiquidAI/LFM3-1.7B"
OTHER = "Qwen/Qwen2.5-0.5B-Instruct"
TEMPLATE = "LFM3_JINJA_TEMPLATE"


def _pair():
    return {
        "prompt": [{"role": "user", "content": "fix foo.py"}],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": [{"role": "assistant", "content": "bad"}],
    }


class _FakeTokenizer:
    """Records apply_chat_template calls and stamps in the loaded template."""

    def __init__(self, pad_token_id=None):
        self.pad_token_id = pad_token_id
        self.pad_token = None
        self.eos_token = "<|endoftext|>"
        self.chat_template = None
        self.render_calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        self.render_calls.append((list(messages), tokenize, add_generation_prompt))
        body = "|".join(f"{m['role']}:{m.get('content', '')}" for m in messages)
        return f"<{self.chat_template or 'BASE'}>{body}</s>"


class _FakeDataset:
    """Stand-in for datasets.Dataset with just the bits load_dpo_dataset uses."""

    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0]) if rows else []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]

    @classmethod
    def from_list(cls, rows):
        return cls(rows)


@contextmanager
def _mocked_dpo(*, is_lfm3=True, pad_token_id=None, template_error=None,
                render=False):
    """Patch heavy imports + LFM3 helpers; yield handles for assertions."""
    tok = _FakeTokenizer(pad_token_id=pad_token_id)
    model = MagicMock(name="base_model")
    peft_model = MagicMock(name="peft_model")
    trainer = MagicMock(name="dpo_trainer")
    dataset = MagicMock(name="dataset")

    transformers = MagicMock(name="transformers")
    transformers.AutoTokenizer.from_pretrained.return_value = tok
    transformers.AutoModelForCausalLM.from_pretrained.return_value = model
    transformers.TrainingArguments.return_value = MagicMock(name="training_args")

    peft = MagicMock(name="peft")
    peft.get_peft_model.return_value = peft_model

    trl = MagicMock(name="trl")
    trl.DPOTrainer.return_value = trainer

    fake_datasets = ModuleType("datasets")
    fake_datasets.Dataset = _FakeDataset

    template = MagicMock(name="load_lfm3_chat_template")
    if template_error is not None:
        template.side_effect = template_error
    else:
        def _apply_template(tokenizer, model_name):
            tokenizer.chat_template = TEMPLATE
            return True
        template.side_effect = _apply_template

    load_ds = MagicMock(name="load_dpo_dataset")
    rendered = {}
    if render:
        def _real_render(tokenizer, pairs):
            rendered["dataset"] = load_dpo_dataset(tokenizer, pairs)
            return rendered["dataset"]
        load_ds.side_effect = _real_render
    else:
        load_ds.return_value = dataset

    manager = Mock()

    with patch.dict(sys.modules, {
        "transformers": transformers,
        "peft": peft,
        "trl": trl,
        "datasets": fake_datasets,
    }), \
        patch("src.lfm3_support.is_lfm3_model", return_value=is_lfm3) as detect, \
        patch("src.lfm3_support.patch_transformers_for_lfm3") as apply_patch, \
        patch("src.lfm3_support.load_lfm3_chat_template", template), \
        patch("src.dpo.load_dpo_dataset", load_ds):
        manager.attach_mock(apply_patch, "patch_transformers_for_lfm3")
        manager.attach_mock(
            transformers.AutoTokenizer.from_pretrained, "tokenizer_from_pretrained")
        manager.attach_mock(template, "load_chat_template")
        manager.attach_mock(load_ds, "load_dpo_dataset")
        yield SimpleNamespace(
            tok=tok, model=model, peft_model=peft_model, trainer=trainer,
            dataset=dataset, rendered=rendered, transformers=transformers,
            peft=peft, trl=trl, detect=detect, apply_patch=apply_patch,
            template=template, load_ds=load_ds, manager=manager,
        )


def test_lfm3_patch_applied_before_tokenizer_and_template():
    pairs = [_pair()]
    with _mocked_dpo(is_lfm3=True) as env:
        assert train_dpo(Config(raw={}), pairs, LFM3, dry_run=True) == 0

    env.detect.assert_called_once_with(LFM3)
    env.apply_patch.assert_called_once_with()
    env.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        LFM3, trust_remote_code=True)
    env.template.assert_called_once_with(env.tok, LFM3)
    env.load_ds.assert_called_once_with(env.tok, pairs)
    env.transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()

    names = [call[0] for call in env.manager.mock_calls]
    assert names.index("patch_transformers_for_lfm3") < names.index(
        "tokenizer_from_pretrained")
    assert names.index("tokenizer_from_pretrained") < names.index(
        "load_chat_template")
    assert names.index("load_chat_template") < names.index("load_dpo_dataset")


def test_non_lfm3_skips_patch_and_chat_template():
    pairs = [_pair()]
    with _mocked_dpo(is_lfm3=False) as env:
        assert train_dpo(Config(raw={}), pairs, OTHER, dry_run=True) == 0

    env.detect.assert_called_once_with(OTHER)
    env.apply_patch.assert_not_called()
    env.template.assert_not_called()
    env.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        OTHER, trust_remote_code=False)
    env.load_ds.assert_called_once_with(env.tok, pairs)
    assert env.tok.chat_template is None


def test_lfm3_chat_template_renders_dpo_pairs():
    pairs = [_pair()]
    with _mocked_dpo(is_lfm3=True, render=True) as env:
        assert train_dpo(Config(raw={}), pairs, LFM3, dry_run=True) == 0
        ds = env.rendered["dataset"]

    # The mock of load_lfm3_chat_template stamped the tokenizer before render.
    assert env.tok.chat_template == TEMPLATE
    assert len(env.tok.render_calls) == 3
    prompt, chosen, rejected = pairs[0]["prompt"], pairs[0]["chosen"], pairs[0]["rejected"]
    assert env.tok.render_calls[0][0] == prompt
    assert env.tok.render_calls[1][0] == prompt + chosen
    assert env.tok.render_calls[2][0] == prompt + rejected
    for _messages, tokenize, add_generation_prompt in env.tok.render_calls:
        assert tokenize is False
        assert add_generation_prompt is False

    assert len(ds) == 1
    assert ds.column_names == ["prompt", "chosen", "rejected"]
    assert f"<{TEMPLATE}>" in ds[0]["prompt"]
    assert "fix foo.py" in ds[0]["prompt"]
    assert "good" in ds[0]["chosen"] and "bad" not in ds[0]["chosen"]
    assert "bad" in ds[0]["rejected"] and "good" not in ds[0]["rejected"]
    # chosen/rejected are the shared prompt prefix plus the assistant turn.
    prefix = ds[0]["prompt"].removesuffix("</s>")
    assert ds[0]["chosen"].startswith(prefix)
    assert ds[0]["rejected"].startswith(prefix)


def test_lfm3_missing_chat_template_fails_closed():
    err = FileNotFoundError("LFM3 chat_template.jinja not found")
    with _mocked_dpo(is_lfm3=True, template_error=err) as env:
        with pytest.raises(FileNotFoundError, match="chat_template.jinja"):
            train_dpo(Config(raw={}), [_pair()], LFM3, dry_run=True)

    env.apply_patch.assert_called_once_with()
    env.template.assert_called_once_with(env.tok, LFM3)
    env.load_ds.assert_not_called()
    env.transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()


@pytest.mark.parametrize(
    "pad_token_id, expected",
    [(None, "<|endoftext|>"), (7, None)],
)
def test_lfm3_pad_token_fallback_precedes_render(pad_token_id, expected):
    captured = {}
    with _mocked_dpo(is_lfm3=True, pad_token_id=pad_token_id) as env:
        def _capture(tokenizer, pairs):
            captured["pad_token"] = tokenizer.pad_token
            return env.dataset
        env.load_ds.side_effect = _capture
        train_dpo(Config(raw={}), [_pair()], LFM3, dry_run=True)
    assert captured["pad_token"] == expected


@pytest.mark.parametrize(
    "is_lfm3, model, trust",
    [(True, LFM3, True), (False, OTHER, False)],
)
def test_train_dpo_full_path_uses_lfm3_contract(is_lfm3, model, trust, tmp_path):
    out = str(tmp_path / "dpo")
    with _mocked_dpo(is_lfm3=is_lfm3) as env:
        assert train_dpo(Config(raw={}), [_pair()], model, output_dir=out) == 0

    env.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
        model, torch_dtype="auto", device_map="auto", trust_remote_code=trust)
    env.peft.get_peft_model.assert_called_once_with(
        env.model, env.peft.LoraConfig.return_value)
    env.trl.DPOTrainer.assert_called_once()
    kwargs = env.trl.DPOTrainer.call_args.kwargs
    assert kwargs["model"] is env.peft_model
    assert kwargs["ref_model"] is None
    assert kwargs["train_dataset"] is env.dataset
    assert kwargs["tokenizer"] is env.tok
    assert kwargs["args"] is env.transformers.TrainingArguments.return_value
    env.trainer.train.assert_called_once_with()
    env.trainer.save_model.assert_called_once_with(out)

    if is_lfm3:
        env.apply_patch.assert_called_once_with()
        env.template.assert_called_once_with(env.tok, model)
    else:
        env.apply_patch.assert_not_called()
        env.template.assert_not_called()
