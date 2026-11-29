"""Mock-based checks that ``src.train`` actually uses the LFM3 helpers.

``patch_if_lfm3`` must be consulted in ``main`` with the effective model name,
and ``load_lfm3_chat_template`` must run on the PEFT tokenizer path *before*
any chat template is rendered. The GPU/PEFT stack is faked so these contracts
are checked without loading a model or downloading anything.
"""
from __future__ import annotations

import copy
import sys
import types

import pytest

import src.train as T
from src.config import _DEFAULTS, Config

LFM3 = "LiquidAI/LFM3-1.7B"
QWEN = "Qwen/Qwen2.5-7B-Instruct"
DATA = [{"messages": [{"role": "user", "content": "q"}]}]


@pytest.fixture(autouse=True)
def _synthetic_admission(monkeypatch):
    """Pure train tests must not consult the physical xwing load."""
    import src.training_admission as admission

    monkeypatch.setattr(
        admission, "read_live", lambda: admission.Decision(True, "synthetic_test")
    )


def _cfg(**train_overrides):
    raw = copy.deepcopy(_DEFAULTS)
    raw["train"].update(train_overrides)
    return Config(raw=raw)


def _stub_main_pipeline(monkeypatch):
    """Bypass disk/GPU work in ``main``; return the fake trainer call log."""
    monkeypatch.setattr(T, "_reject_held_out", lambda path: "clean")
    monkeypatch.setattr(T, "validate_dataset", lambda path: DATA)
    monkeypatch.setattr(T, "_resolve_backend", lambda cfg: "peft")
    calls = []
    monkeypatch.setattr(
        T,
        "_train_peft",
        lambda cfg, data, tokenized_ds=None: calls.append(data) or 0,
    )
    return calls


# ── patch_if_lfm3 in main() ──────────────────────────────────────────────────

def test_main_calls_patch_if_lfm3_with_configured_model(monkeypatch):
    _stub_main_pipeline(monkeypatch)
    seen = []
    monkeypatch.setattr(T, "patch_if_lfm3", lambda name: seen.append(name) or False)
    monkeypatch.delenv("TRAIN_MODEL_NAME", raising=False)

    assert T.main(_cfg(model_name=QWEN)) == 0
    assert seen == [QWEN]


def test_main_passes_env_model_override_to_patch_if_lfm3(monkeypatch):
    _stub_main_pipeline(monkeypatch)
    seen = []
    monkeypatch.setattr(T, "patch_if_lfm3", lambda name: seen.append(name) or False)
    monkeypatch.setenv("TRAIN_MODEL_NAME", LFM3)

    assert T.main(_cfg(model_name=QWEN)) == 0
    assert seen == [LFM3], "env override wins over config for patch selection"


def test_main_true_from_patch_if_lfm3_installs_dynamic_module_preimport(monkeypatch):
    import transformers

    _stub_main_pipeline(monkeypatch)
    monkeypatch.setattr(T, "patch_if_lfm3", lambda name: True)
    monkeypatch.delenv("TRAIN_MODEL_NAME", raising=False)

    fake_dmu = types.ModuleType("transformers.dynamic_module_utils")

    def original_get_class_in_module(class_name, module_path, force_reload=False):
        return class_name, module_path, force_reload

    fake_dmu.get_class_in_module = original_get_class_in_module
    monkeypatch.setattr(transformers, "dynamic_module_utils", fake_dmu, raising=False)
    monkeypatch.setitem(sys.modules, "transformers.dynamic_module_utils", fake_dmu)

    assert T.main(_cfg(model_name=LFM3)) == 0
    wrapped = fake_dmu.get_class_in_module
    assert wrapped is not original_get_class_in_module
    # The wrapper preserves the call signature of the original helper.
    assert wrapped("Lfm3Config", "/some/module") == ("Lfm3Config", "/some/module", False)


# ── load_lfm3_chat_template in _train_peft() ─────────────────────────────────

def _install_fake_train_stack(monkeypatch):
    """Stand in for torch/peft/transformers/trl/datasets imports in _train_peft."""
    log = {}

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kwargs: kwargs
    fake_peft.get_peft_model = lambda model, lora: model
    fake_peft.prepare_model_for_kbit_training = lambda model: model

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"

        @classmethod
        def from_pretrained(cls, name, **kwargs):
            log["tokenizer_name"] = name
            return cls()

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "rendered"

        def save_pretrained(self, path):
            pass

    class FakeModel:
        def print_trainable_parameters(self):
            pass

    def fake_model_from_pretrained(path, **kwargs):
        log["model_path"] = path
        return FakeModel()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = FakeTokenizer
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=fake_model_from_pretrained
    )

    class FakeSFTTrainer:
        def __init__(self, **kwargs):
            log["trainer_kwargs"] = kwargs

        def train(self):
            log["trained"] = True

    fake_trl = types.ModuleType("trl")
    fake_trl.SFTTrainer = FakeSFTTrainer

    class FakeDataset:
        @staticmethod
        def from_dict(mapping):
            log["dataset"] = mapping
            return mapping

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeDataset

    for name, module in (
        ("torch", fake_torch),
        ("peft", fake_peft),
        ("transformers", fake_tf),
        ("trl", fake_trl),
        ("datasets", fake_datasets),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(T, "_training_args", lambda t, model=None, rocm=False: "args")
    monkeypatch.setattr(T, "_save", lambda model, tokenizer, t: None)
    monkeypatch.setattr(T, "_detect_rocm", lambda: False)
    log["Tokenizer"] = FakeTokenizer
    return log


def test_train_peft_applies_lfm3_chat_template_before_rendering(monkeypatch):
    log = _install_fake_train_stack(monkeypatch)
    events, calls = [], []
    monkeypatch.setenv("TRAIN_MODEL_NAME", LFM3)
    monkeypatch.setattr(T, "is_lfm3_model", lambda name: name == LFM3)

    def fake_load_template(tokenizer, name, *extra):
        events.append("chat_template")
        calls.append((tokenizer, name, extra))
        return True

    monkeypatch.setattr(T, "load_lfm3_chat_template", fake_load_template)
    original_build = T._build_texts
    monkeypatch.setattr(
        T,
        "_build_texts",
        lambda *a, **kw: events.append("build_texts") or original_build(*a, **kw),
    )

    assert T._train_peft(_cfg(model_name=QWEN, load_in_4bit=False), DATA) == 0
    # Template load must happen on the tokenizer that reaches the trainer,
    # and before any text is rendered from it.
    assert events == ["chat_template", "build_texts"]
    assert len(calls) == 1
    tokenizer, name, extra = calls[0]
    assert name == LFM3
    assert extra == ()
    assert isinstance(tokenizer, log["Tokenizer"])
    assert log["trainer_kwargs"]["processing_class"] is tokenizer
    assert log["trained"] is True


def test_train_peft_skips_chat_template_for_non_lfm3(monkeypatch):
    log = _install_fake_train_stack(monkeypatch)
    calls = []
    monkeypatch.setenv("TRAIN_MODEL_NAME", QWEN)
    monkeypatch.setattr(T, "is_lfm3_model", lambda name: False)
    monkeypatch.setattr(
        T, "load_lfm3_chat_template", lambda *a, **kw: calls.append((a, kw)) or True
    )

    assert T._train_peft(_cfg(model_name=QWEN, load_in_4bit=False), DATA) == 0
    assert calls == []
    assert log["trained"] is True


def test_train_peft_propagates_chat_template_failure(monkeypatch):
    """A missing template must abort training, not fall back to a guess."""
    log = _install_fake_train_stack(monkeypatch)
    monkeypatch.setenv("TRAIN_MODEL_NAME", LFM3)
    monkeypatch.setattr(T, "is_lfm3_model", lambda name: True)

    def fail(*args, **kwargs):
        raise FileNotFoundError("no chat_template.jinja")

    monkeypatch.setattr(T, "load_lfm3_chat_template", fail)

    with pytest.raises(FileNotFoundError):
        T._train_peft(_cfg(model_name=LFM3, load_in_4bit=False), DATA)
    assert "trained" not in log
