"""Hermetic ``src.train.main()`` admission / dry-run regressions.

No GPU, no model or tokenizer download, no network, and no real
transformers/torch work. The heavy third-party modules are replaced in
``sys.modules`` with inert, recording stubs before any code path can import
them, and every dataset/backend edge is either a tiny synthetic JSONL under
pytest's ``tmp_path`` or an explicit fake. Run against the scratch TMPDIR
(the same one the launch scripts export):

    TMPDIR=/media/scott/data/finetune-staging/tmp/pytest-slice-140 \
        pytest tests/test_train_main_hermetic.py
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import types

import pytest

from src import train as T
from src import training_admission as A
from src.config import _DEFAULTS, Config


@pytest.fixture(autouse=True)
def _scratch_tmpdir(monkeypatch):
    """Any temp file produced by code under test lands on the scratch mount."""
    scratch = os.environ.get("TMPDIR") or "/media/scott/data/finetune-staging/tmp"
    try:
        os.makedirs(scratch, exist_ok=True)
    except OSError:
        scratch = tempfile.gettempdir()
    monkeypatch.setenv("TMPDIR", scratch)


def _forbidden(label):
    """A fake that fails loudly if a protected code path is reached."""
    def fail(*args, **kwargs):
        raise AssertionError(f"{label} reached in hermetic main() test")
    return fail


@pytest.fixture
def hermetic(monkeypatch):
    """Install inert stubs for every heavy import main() could trigger.

    Returns a small mutable state dict used to inspect/configure the fakes:

    * ``tokenizer_names`` — model names passed to ``AutoTokenizer.from_pretrained``.
    * ``tokenizer_error`` — exception to raise from that fake (to exercise the
      dry-run tokenizer-failure branch).
    * ``holdout_calls`` — dataset paths passed through the holdout gate shim.
    """
    state = {"tokenizer_names": [], "tokenizer_error": None, "holdout_calls": []}

    class FakeTokenizer:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "<" + "|".join(f"{m['role']}:{m['content']}" for m in msgs) + ">"

    def fake_tokenizer_load(name, *args, **kwargs):
        state["tokenizer_names"].append(name)
        if state["tokenizer_error"] is not None:
            raise state["tokenizer_error"]
        return FakeTokenizer()

    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.float16 = "fp16"
    torch.version = types.SimpleNamespace(hip=None)
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    tf = types.ModuleType("transformers")
    tf.__path__ = []  # let `import transformers.<sub>` resolve from sys.modules
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=fake_tokenizer_load)
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=_forbidden("model load"))
    tf.TrainingArguments = _forbidden("TrainingArguments")
    tf.BitsAndBytesConfig = _forbidden("BitsAndBytesConfig")
    tf.PreTrainedTokenizerFast = _forbidden("PreTrainedTokenizerFast")

    dmu = types.ModuleType("transformers.dynamic_module_utils")
    dmu.get_class_in_module = lambda *args, **kwargs: object

    trl = types.ModuleType("trl")
    trl.SFTTrainer = _forbidden("SFTTrainer")
    datasets = types.ModuleType("datasets")
    datasets.Dataset = types.SimpleNamespace(from_dict=_forbidden("Dataset.from_dict"))

    stubs = {
        "torch": torch,
        "transformers": tf,
        "transformers.configuration_utils": types.ModuleType("transformers.configuration_utils"),
        "transformers.utils": types.ModuleType("transformers.utils"),
        "transformers.modeling_rope_utils": types.ModuleType("transformers.modeling_rope_utils"),
        "transformers.dynamic_module_utils": dmu,
        "peft": types.ModuleType("peft"),
        "trl": trl,
        "datasets": datasets,
        "unsloth": types.ModuleType("unsloth"),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    # Host/operator env must not leak into a hermetic run.
    for key in ("ROCM_PATH", "HSA_PATH", "TRAIN_MODEL_NAME", "TRAIN_DATASET_DIR",
                "TRAIN_TOKENIZED_DIR", "TRAIN_OUTPUT_DIR", "TRAIN_ALLOW_UNVERIFIED",
                "TRAIN_SKIP_HOLDOUT_CHECK", "TRAIN_LOAD_4BIT", "TRAIN_TARGET_MODULES",
                "TRAIN_MAX_SEQ_LENGTH"):
        monkeypatch.delenv(key, raising=False)

    def fake_holdout(path):
        state["holdout_calls"].append(path)
        return "clean"

    monkeypatch.setattr(T, "_reject_held_out", fake_holdout)
    return state


@pytest.fixture
def corpus(tmp_path, hermetic):
    """A tiny, clean JSONL corpus and a Config pointing at it."""
    ds = tmp_path / "datasets"
    ds.mkdir()
    rows = [
        {"messages": [{"role": "user", "content": f"q{i}"},
                      {"role": "assistant", "content": f"a{i}"}]}
        for i in range(3)
    ]
    (ds / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    raw = copy.deepcopy(_DEFAULTS)
    raw["paths"]["dataset_dir"] = str(ds)
    raw["train"]["model_name"] = "Fake/TestTokenizer"
    return Config(raw=raw), rows, ds


# ── admission gate (real training path) ────────────────────────────────────────

@pytest.mark.parametrize("reason", [
    "stop_file", "resident_inference", "telemetry_unavailable",
])
def test_denial_holds_before_dataset_or_gpu_work(
    hermetic, corpus, monkeypatch, capsys, reason,
):
    cfg, _, _ = corpus
    reads = []

    def denied():
        reads.append("read_live")
        return A.Decision(False, reason)

    monkeypatch.setattr(A, "read_live", denied)
    monkeypatch.setattr(T, "validate_dataset", _forbidden("validate_dataset"))
    monkeypatch.setattr(T, "_resolve_backend", _forbidden("_resolve_backend"))
    monkeypatch.setattr(T, "_train_peft", _forbidden("_train_peft"))
    monkeypatch.setattr(T, "_train_unsloth", _forbidden("_train_unsloth"))

    assert T.main(cfg) == 78
    out = capsys.readouterr().out
    assert f"[train-admission] HOLD: {reason}" in out
    assert reads == ["read_live"]
    assert hermetic["holdout_calls"] == []
    assert hermetic["tokenizer_names"] == []


def test_admission_crash_fails_closed(hermetic, corpus, monkeypatch, capsys):
    """A read failure denies work instead of assuming free GPU capacity."""
    cfg, _, _ = corpus
    monkeypatch.setattr(A, "read_live", _forbidden("read_live"))
    monkeypatch.setattr(T, "_reject_held_out", _forbidden("_reject_held_out"))
    monkeypatch.setattr(T, "validate_dataset", _forbidden("validate_dataset"))

    assert T.main(cfg) == 78
    assert "[train-admission] HOLD: admission_unavailable" in capsys.readouterr().out
    assert hermetic["tokenizer_names"] == []


def test_admitted_run_reaches_dataset_then_backend(hermetic, corpus, monkeypatch, capsys):
    """When admitted, main() still verifies the corpus and dispatches training."""
    cfg, rows, ds = corpus
    monkeypatch.setattr(A, "read_live", lambda: A.Decision(True, "admitted"))
    dispatched = {}

    def fake_train(cfg_arg, data, tokenized_ds=None):
        dispatched["data"] = data
        dispatched["tokenized_ds"] = tokenized_ds
        return 0

    monkeypatch.setattr(T, "_train_peft", fake_train)
    monkeypatch.setattr(T, "_train_unsloth", _forbidden("_train_unsloth"))

    assert T.main(cfg) == 0
    out = capsys.readouterr().out
    assert "3 examples loaded from" in out
    assert "backend = peft" in out
    assert dispatched == {"data": rows, "tokenized_ds": None}
    assert hermetic["holdout_calls"] == [str(ds / "train.jsonl")]
    assert hermetic["tokenizer_names"] == []  # no tokenizer work outside dry-run


# ── dry-run path (CPU-only, no admission) ─────────────────────────────────────

def test_dry_run_skips_admission_and_renders_samples(
    hermetic, corpus, monkeypatch, capsys,
):
    cfg, _, _ = corpus
    monkeypatch.setattr(A, "read_live", _forbidden("read_live on dry-run"))
    monkeypatch.setattr(T, "_train_peft", _forbidden("_train_peft"))

    assert T.main(cfg, dry_run=True) == 0
    out = capsys.readouterr().out
    assert "dry-run: validating dataset + tokenization only" in out
    assert "rendered 3 sample texts; first len=" in out
    assert "dry-run OK" in out
    assert hermetic["tokenizer_names"] == ["Fake/TestTokenizer"]
    assert len(hermetic["holdout_calls"]) == 1


def test_dry_run_with_pretokenized_dataset_uses_arrow_rows(
    hermetic, corpus, monkeypatch, capsys,
):
    cfg, _, _ = corpus
    tokenized = [{"input_ids": [11, 22, 33]}]

    import src.binarize as B
    monkeypatch.setattr(B, "load_tokenized", lambda path: tokenized)
    monkeypatch.setattr(T, "_render_sample_texts", _forbidden("_render_sample_texts"))

    assert T.main(cfg, dry_run=True, tokenized_dir="/fake/arrow") == 0
    out = capsys.readouterr().out
    assert "pre-tokenized dataset loaded from /fake/arrow" in out
    assert "tokenized dataset rows=1; first input_ids len=3" in out
    assert "dry-run OK" in out
    assert hermetic["tokenizer_names"] == ["Fake/TestTokenizer"]


def test_dry_run_tokenizer_failure_is_reported_not_fatal(
    hermetic, corpus, monkeypatch, capsys,
):
    cfg, _, _ = corpus
    hermetic["tokenizer_error"] = RuntimeError("offline-no-tokenizer")
    monkeypatch.setattr(A, "read_live", _forbidden("read_live on dry-run"))

    assert T.main(cfg, dry_run=True) == 0
    out = capsys.readouterr().out
    assert "dry-run tokenizer check failed: offline-no-tokenizer" in out
    assert "dry-run OK" not in out


def test_dry_run_max_examples_limits_rendered_samples(corpus, capsys):
    cfg, _, _ = corpus

    assert T.main(cfg, dry_run=True, max_examples=1) == 0
    out = capsys.readouterr().out
    assert "--max-examples=1: using first 1 examples" in out
    assert "rendered 1 sample texts" in out


def test_dry_run_lfm3_patch_branch_is_hermetic(
    hermetic, corpus, monkeypatch, capsys,
):
    """The LFM3 pre-import branch must also work against stubbed transformers."""
    cfg, _, _ = corpus
    cfg.raw["train"]["model_name"] = "LiquidAI/LFM3-1.7B"
    monkeypatch.setattr(
        T, "patch_if_lfm3", lambda name: name == "LiquidAI/LFM3-1.7B"
    )

    assert T.main(cfg, dry_run=True) == 0
    out = capsys.readouterr().out
    assert "dry-run OK" in out
    assert hermetic["tokenizer_names"] == ["LiquidAI/LFM3-1.7B"]
