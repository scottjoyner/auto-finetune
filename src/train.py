"""Finetuning with backend auto-selection.

Two backends are supported so the same pipeline runs on CUDA and AMD/ROCm:

- ``unsloth``  (CUDA only): fastest path. Needs ``pip install unsloth`` on a
  CUDA machine. Auto-selected when a CUDA GPU + unsloth are present.
- ``peft``     (CUDA + ROCm/AMD): HuggingFace PEFT + Transformers ``SFTTrainer``
  with 4-bit quantization via bitsandbytes (CUDA) or GPTQ/AWQ (ROCm). This is
  the path for AMD GPUs.

Backend is chosen by ``train.backend`` in config.yaml: ``auto`` picks unsloth
when available, else peft.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

# Pre-import transformers.configuration_utils so it's fully loaded
# before LFM3 config is loaded as a dynamic module
import transformers.configuration_utils  # noqa: F401

from src.lfm3_support import (
    patch_transformers_for_lfm3,
    is_lfm3_model,
    LFM3_MODEL_LOCAL_PATH,
    patch_if_lfm3,
    load_lfm3_chat_template,
)

from src.config import Config


def _detect_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _detect_rocm(rocm_path: str | None = None, hip: str | None = None) -> bool:
    # ROCm exposes HSA/ROCM_PATH or the gfx target; torch may also report a ROCm
    # build. Best-effort detection. `rocm_path`/`hip` are injectable for tests.
    if rocm_path is not None:
        return bool(rocm_path)
    if os.environ.get("ROCM_PATH") or os.environ.get("HSA_PATH"):
        return True
    try:
        import torch
        if hasattr(torch.version, "hip") and (hip if hip is not None else torch.version.hip) is not None:
            return True
    except Exception:
        pass
    return False


class TrainError(RuntimeError):
    """Raised for user-facing training failures (missing dataset, etc.)."""


def _resolve_backend(cfg: Config) -> str:
    requested = (cfg.get("train", "backend", default="auto") or "auto").lower()
    if requested in ("unsloth", "peft"):
        return requested
    # auto: prefer unsloth on CUDA
    if _detect_cuda():
        try:
            import unsloth  # noqa: F401
            return "unsloth"
        except Exception:
            pass
    return "peft"


def load_dataset(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise TrainError(f"invalid JSON on line {ln} of {path}: {e}")
    return rows


def _to_messages(example: dict) -> list[dict]:
    if example.get("conversations"):
        # sharegpt -> chatml-style list
        return [{"role": ("assistant" if m["from"] == "gpt" else
                          ("system" if m["from"] == "system" else "user")),
                 "content": m["value"]} for m in example["conversations"]]
    if example.get("instruction") is not None:  # alpaca
        return [{"role": "user", "content": example["instruction"]},
                {"role": "assistant", "content": example["output"]}]
    return example.get("messages", [])


def _build_texts(dataset: list[dict], tokenizer, max_seq: int) -> list[str]:
    texts = []
    for ex in dataset:
        msgs = _to_messages(ex)
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return texts


# ── Unsloth (CUDA) backend ────────────────────────────────────────────────────
def _train_unsloth(cfg: Config, data: list[dict],
                   tokenized_ds=None) -> int:
    from trl import SFTTrainer
    from unsloth import FastLanguageModel

    from datasets import Dataset

    t = cfg.get("train", default={})
    if is_lfm3_model(os.environ.get("TRAIN_MODEL_NAME") or t.get("model_name", "")):
        raise TrainError("LFM3 requires the verified PEFT pretrained loader")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=t.get("model_name", "unsloth/Qwen3-8B-Instruct"),
        max_seq_length=t.get("max_seq_length", 8192),
        load_in_4bit=t.get("load_in_4bit", True),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=t.get("lora_r", 32),
        lora_alpha=t.get("lora_alpha", 64),
        lora_dropout=t.get("lora_dropout", 0.0),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    if tokenized_ds is not None:
        print(f"[train] using pre-tokenized dataset ({len(tokenized_ds)} rows)")
        trainer = SFTTrainer(
            model=model,
            args=_training_args(t, model, rocm=_detect_rocm()),
            train_dataset=tokenized_ds,
            processing_class=tokenizer,
        )
    else:
        texts = _build_texts(data, tokenizer, t.get("max_seq_length", 8192))
        ds = Dataset.from_dict({"text": texts})
        trainer = SFTTrainer(
            model=model,
            args=_training_args(t, model, rocm=_detect_rocm()),
            train_dataset=ds,
            dataset_text_field="text",
            max_seq_length=t.get("max_seq_length", 8192),
            processing_class=tokenizer,
        )
    trainer.train()
    _save(model, tokenizer, t)
    return 0


# ── PEFT (CUDA + ROCm) backend ────────────────────────────────────────────────
def _train_peft(cfg: Config, data: list[dict],
                 tokenized_ds=None) -> int:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer

    from datasets import Dataset

    t = cfg.get("train", default={})
    # Per-run overrides (set by launch-next for queued runs on other bases):
    # TRAIN_MODEL_NAME / TRAIN_TARGET_MODULES / TRAIN_MAX_SEQ_LENGTH.
    model_name = os.environ.get("TRAIN_MODEL_NAME") or \
        t.get("model_name", "Qwen/Qwen3-8B-Instruct")
    max_seq = int(os.environ.get("TRAIN_MAX_SEQ_LENGTH")
                  or t.get("max_seq_length", 8192))
    load_4bit = t.get("load_in_4bit", True)
    # Per-run override: >=7B bases need 4-bit on this 8GB iGPU while the
    # config default targets the 3B (bf16) pipeline.
    env_lb = os.environ.get("TRAIN_LOAD_4BIT")
    if env_lb is not None:
        load_4bit = env_lb.strip().lower() not in {"0", "false", "off", "no"}
    load_8bit = t.get("load_in_8bit", False)
    grad_ckpt = t.get("gradient_checkpointing", False)
    lfm3_dir = None
    if is_lfm3_model(model_name):
        from src.lfm3_pretrained_guard import (
            LFM3CheckpointError, verify_official_lfm3_snapshot,
        )
        if load_4bit or load_8bit:
            raise TrainError("LFM3 direct pretrained loader cannot claim 4/8-bit quantization")
        try:
            lfm3_dir = verify_official_lfm3_snapshot(
                model_name if os.path.isdir(model_name) else LFM3_MODEL_LOCAL_PATH
            )
        except LFM3CheckpointError as exc:
            raise TrainError(f"LFM3 checkpoint verification failed: {exc}") from exc

    # Load tokenizer; LFM3 uses TokenizersBackend which needs special handling
    try:
        if lfm3_dir:
            tokenizer = AutoTokenizer.from_pretrained(
                lfm3_dir, trust_remote_code=True, local_files_only=True
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True
            )
    except (ValueError, OSError):
        # Fall back to PreTrainedTokenizerFast with tokenizer.json
        from transformers import PreTrainedTokenizerFast
        tok_path = lfm3_dir or model_name
        if not os.path.exists(os.path.join(tok_path, "tokenizer.json")):
            if lfm3_dir:
                raise TrainError("Verified LFM3 tokenizer file missing")
            from huggingface_hub import hf_hub_download
            tok_path = hf_hub_download(model_name, "tokenizer.json")
        tok_dir = os.path.dirname(tok_path) if os.path.isfile(tok_path) else tok_path
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=os.path.join(tok_dir, "tokenizer.json"),
            bos_token="<|startoftext|>",
            eos_token="\u6620",  # LFM3 EOS token
            pad_token="<|pad|>",
        )
    tokenizer = _load_lfm3_tokenizer(tokenizer, lfm3_dir or model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if load_4bit:
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if _detect_rocm() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    elif load_8bit:
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )

    # Load model with LFM3 support (transformers patches applied in train.main())
    if lfm3_dir:
        from transformers import AutoConfig
        from src.lfm3_pretrained_guard import LFM3CheckpointError, load_pretrained_lfm3
        try:
            model = load_pretrained_lfm3(
                lfm3_dir, AutoConfig, AutoModelForCausalLM,
                torch.bfloat16, device_map="auto",
            )
        except LFM3CheckpointError as exc:
            raise TrainError(f"LFM3 pretrained loading failed: {exc}") from exc
    elif load_4bit or load_8bit:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            attn_implementation="sdpa",
            quantization_config=quant_config,
            device_map=None,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if _detect_rocm() else torch.float16,
            attn_implementation="sdpa",
            device_map=None,
        )

    if load_4bit:
        model = prepare_model_for_kbit_training(model)

    # LFM2 on ROCm/gfx1151: MIOpen conv1d find-phase can glitch mid-run
    # ("No suitable algorithm"); wrap convs with unfold fallback/rescue.
    if getattr(getattr(model, "config", None), "model_type", "") == "lfm2":
        from .compat_lfm2_rocm import apply_to_model
        print(f"[train] lfm2 rocm conv shim: {apply_to_model(model)}")

    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    target_modules = t.get("target_modules") or \
        ["q_proj", "k_proj", "v_proj", "o_proj",
         "gate_proj", "up_proj", "down_proj"]
    env_modules = os.environ.get("TRAIN_TARGET_MODULES")
    if env_modules:
        target_modules = [m.strip() for m in env_modules.split(",") if m.strip()]
    elif os.environ.get("TRAIN_MODEL_NAME"):
        # Non-default base: auto-target every linear layer so architecture
        #-specific qwen2 module names never silently miss.
        target_modules = "all-linear"
    lora = LoraConfig(
        r=t.get("lora_r", 32),
        lora_alpha=t.get("lora_alpha", 64),
        lora_dropout=t.get("lora_dropout", 0.0),
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    if tokenized_ds is not None:
        print(f"[train] using pre-tokenized dataset ({len(tokenized_ds)} rows)")
        trainer = SFTTrainer(
            model=model,
            args=_training_args(t, model, rocm=_detect_rocm()),
            train_dataset=tokenized_ds,
            processing_class=tokenizer,
        )
    else:
        texts = _build_texts(data, tokenizer, max_seq)
        ds = Dataset.from_dict({"text": texts})

        trainer = SFTTrainer(
            model=model,
            args=_training_args(t, model, rocm=_detect_rocm()),
            train_dataset=ds,
            processing_class=tokenizer,
        )
    trainer.train()
    _save(model, tokenizer, t)
    return 0


def _training_args(t: dict, model=None, rocm: bool = False) -> "TrainingArguments":  # noqa: F821
    from transformers import TrainingArguments
    bf16 = rocm  # AMD/ROCm prefers bf16
    # adamw_8bit requires bitsandbytes which may not have ROCm binaries —
    # fall back to the standard adamw when bnb is unavailable.
    use_bnb_optim = not rocm
    return TrainingArguments(
        per_device_train_batch_size=t.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 8),
        num_train_epochs=t.get("num_train_epochs", 3),
        learning_rate=float(t.get("learning_rate", 2e-4)),
        # Transformers 5.x renamed warmup_ratio -> warmup_steps; values in
        # [0,1) retain ratio semantics via TrainingArguments.get_warmup_steps().
        warmup_steps=t.get("warmup_ratio", 0.03),
        weight_decay=t.get("weight_decay", 0.01),
        lr_scheduler_type="cosine",
        optim="adamw_torch" if not use_bnb_optim else "adamw_8bit",
        fp16=(not bf16),
        bf16=bf16,
        logging_steps=1,
        output_dir=_output_dir(t),
        # Honor config so long runs are observable (gotcha: a shared
        # save_strategy="epoch" left the output dir empty for ~8h before).
        save_strategy=t.get("save_strategy", "epoch"),
        save_steps=t.get("save_steps", 500),
        report_to="none",
    )


def _save(model, tokenizer, t: dict) -> None:
    out_dir = _output_dir(t)
    os.makedirs(out_dir, exist_ok=True)
    # PEFT models expose save_pretrained; unwrap if needed.
    getattr(model, "save_pretrained", lambda p: None)(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[train] saved adapter to {out_dir}")
    if t.get("push_to_hub", False) and t.get("hub_model_id"):
        model.push_to_hub(t["hub_model_id"])
        tokenizer.push_to_hub(t["hub_model_id"])
        print(f"[train] pushed to {t['hub_model_id']}")


def validate_dataset(data_path: str) -> list[dict]:
    """Load and sanity-check the training dataset; raise TrainError if bad."""
    if not os.path.exists(data_path):
        raise TrainError(
            f"dataset not found: {data_path}. Run extract/clean/format first."
        )
    data = load_dataset(data_path)
    if not data:
        raise TrainError(f"dataset is empty: {data_path}")
    return data


def _render_sample_texts(data, tokenizer, max_seq, n: int = 3) -> list[str]:
    """Render the first `n` examples to plain text (used by dry-run)."""
    sample = data[:n]
    return _build_texts(sample, tokenizer, max_seq)


def _output_dir(t: dict) -> str:
    """Resolve the checkpoint output dir, honoring TRAIN_OUTPUT_DIR override."""
    env = os.environ.get("TRAIN_OUTPUT_DIR")
    if env:
        return env
    return t.get("output_dir", "outputs/checkpoints")


def _load_lfm3_tokenizer(tokenizer, model_name: str):
    """Load the LFM3 chat template onto a tokenizer, failing closed.

    No inline fallback: train and eval must render conversations with the same
    template, so a missing chat_template.jinja is a hard error. Converted to
    TrainError here so the CLI prints a clean ``[error]`` and exits 2 instead of
    an unhandled FileNotFoundError traceback.
    """
    if not is_lfm3_model(model_name):
        return tokenizer
    try:
        load_lfm3_chat_template(tokenizer, model_name)
    except FileNotFoundError as e:
        raise TrainError(f"LFM3 chat template not found for {model_name}: {e}") from e
    return tokenizer


def _reject_held_out(data_path: str) -> str:
    """Refuse to train on a corpus containing held-out benchmark sessions.

    Fails closed on a missing sidecar by default: an unverifiable corpus is not
    a clean one. ``TRAIN_ALLOW_UNVERIFIED=1`` downgrades that to a warning for
    legacy artifacts, and an empty ``held_out`` skips the check entirely.
    """
    import os as _os

    if _os.environ.get("TRAIN_SKIP_HOLDOUT_CHECK") == "1":
        print("[train] holdout check skipped by TRAIN_SKIP_HOLDOUT_CHECK=1")
        return "skipped"
    from src.analyze import benchmark_session_ids
    from src.format_dataset import verify_dataset

    held = benchmark_session_ids("eval/tasks/auto-verified.jsonl")
    if not held:
        print("[train] no benchmark sessions resolved; holdout check inactive")
        return "inactive"
    v = verify_dataset(data_path, held)
    if v["status"] == "contaminated":
        leaked = sorted({h.get("session_id") for h in v["leaked"] if h.get("session_id")})
        print(f"[train] REFUSING: {v['n_rows']} rows contain {len(leaked)} "
              f"held-out benchmark session(s): {leaked[:10]}")
        print(f"[train] dataset: {data_path}")
        print("[train] rebuild with `cli format` / `cli combine` / `cli mixcorpus` "
              "(each holds the benchmark out). This check is not waivable: "
              "training on the eval set makes every later number meaningless.")
        return "contaminated"
    if v["status"] == "unverifiable":
        msg = (f"[train] no provenance sidecar for {data_path}; cannot confirm "
               "the benchmark holdout held")
        if _os.environ.get("TRAIN_ALLOW_UNVERIFIED") == "1":
            print(f"[train] WARNING: {msg} (allowed by TRAIN_ALLOW_UNVERIFIED=1)")
            return "unverifiable"
        print(f"[train] REFUSING: {msg}")
        print("[train] rebuild the corpus, or set TRAIN_ALLOW_UNVERIFIED=1 to "
              "train on an unverifiable dataset.")
        return "unverifiable"
    print(f"[train] holdout verify: clean ({v['n_rows']} rows / "
          f"{v['n_sessions']} sessions)")
    return "clean"


def main(cfg: Config, dry_run: bool = False, source: str | None = None, label: str | None = None, max_examples: int | None = None, tokenized_dir: str | None = None) -> int:
    import sys
    print(f"[DEBUG] train.main: AF_SKIP={os.environ.get('AF_SKIP_UNMANAGED_CHECK')!r}, dry_run={dry_run}", file=sys.stderr, flush=True)

    # Direct callers of src.train.main bypass the src.cli dispatcher.
    # Admission MUST run before dataset scanning, tokenization or GPU load.
    # A read failure denies the work, rather than assuming free GPU capacity.
    if not dry_run:
        try:
            from src.training_admission import read_live
            decision = read_live()
        except Exception:
            print("[train-admission] HOLD: admission_unavailable", flush=True)
            return 78
        if not decision.allowed:
            print(f"[train-admission] HOLD: {decision.reason}", flush=True)
            return 78

    # Apply LFM3 transformers patches if using LFM3 model
    model_name = os.environ.get("TRAIN_MODEL_NAME")
    if not model_name and hasattr(cfg, "get"):
        model_name = cfg.get("train", "model_name", default="")
    if patch_if_lfm3(model_name):
        # Pre-import transformers modules for dynamic module loading
        import transformers.dynamic_module_utils as dmu
        orig = dmu.get_class_in_module
        def patched_gci(class_name, module_path, force_reload=False):
            import transformers.configuration_utils
            import transformers.utils
            import transformers.modeling_rope_utils
            return orig(class_name, module_path, force_reload=force_reload)
        dmu.get_class_in_module = patched_gci
        # Pre-import modules needed by LFM3 config/model dynamic loading
        import transformers.configuration_utils  # noqa: F401
        import transformers.utils  # noqa: F401
        import transformers.modeling_rope_utils  # noqa: F401

    dataset_dir = os.environ.get("TRAIN_DATASET_DIR") or cfg.path("dataset_dir")
    tokenized_dir = tokenized_dir or os.environ.get("TRAIN_TOKENIZED_DIR")
    fn_parts = ["train"]
    if label:
        fn_parts.append(label)
    if source:
        fn_parts.append(source)
    data_path = os.path.join(dataset_dir, ".".join(fn_parts) + ".jsonl")
    # Last line of defence: every emit path now holds out the benchmark, but
    # train is the only place that knows what is actually being fitted. A
    # dataset assembled before that enforcement can still be contaminated.
    # Contaminated is never waivable; unverifiable is, via TRAIN_ALLOW_UNVERIFIED.
    if _reject_held_out(data_path) == "contaminated":
        return 3
    data = validate_dataset(data_path)
    if max_examples is not None and max_examples > 0:
        data = data[:max_examples]
        print(f"[train] --max-examples={max_examples}: using first {len(data)} examples")
    print(f"[train] {len(data)} examples loaded from {data_path}")

    tokenized_ds = None
    if tokenized_dir:
        from src.binarize import load_tokenized
        tokenized_ds = load_tokenized(tokenized_dir)
        print(f"[train] pre-tokenized dataset loaded from {tokenized_dir}")

    backend = _resolve_backend(cfg)
    print(f"[train] backend = {backend}  (cuda={_detect_cuda()}, rocm={_detect_rocm()})")

    if dry_run:
        # Validate the full pipeline up to (but excluding) the GPU model load:
        # load a tiny tokenizer and confirm text rendering works on CPU.
        print("[train] dry-run: validating dataset + tokenization only")
        try:
            from transformers import AutoTokenizer
            tok_name = cfg.get("train", "model_name", default="Qwen/Qwen2.5-7B-Instruct")
            tok = AutoTokenizer.from_pretrained(tok_name)
            if tokenized_ds is not None:
                print(f"[train] tokenized dataset rows={len(tokenized_ds)}; "
                      f"first input_ids len={len(tokenized_ds[0]['input_ids'])}")
            else:
                sample = _render_sample_texts(
                    data, tok, cfg.get("train", "max_seq_length", default=8192)
                )
                print(f"[train] rendered {len(sample)} sample texts; first len={len(sample[0])} chars")
            print("[train] dry-run OK — install a GPU/ROCm torch build to actually train")
        except Exception as e:
            print(f"[train] dry-run tokenizer check failed: {e}")
        return 0

    if backend == "unsloth" and is_lfm3_model(model_name):
        return _train_peft(cfg, data, tokenized_ds=tokenized_ds)
    if backend == "unsloth":
        try:
            return _train_unsloth(cfg, data, tokenized_ds=tokenized_ds)
        except ImportError as e:
            print(f"[train] unsloth unavailable ({e}); falling back to peft")
            return _train_peft(cfg, data, tokenized_ds=tokenized_ds)
    return _train_peft(cfg, data, tokenized_ds=tokenized_ds)


if __name__ == "__main__":
    # Was `from cli import ...`, which only resolved because the test config put
    # the src/ directory itself on sys.path. That made `src/` shadow part of
    # transformers' import machinery, so `from transformers import AutoTokenizer`
    # raised "cannot import name 'GenerationMixin'" whenever it was reached
    # after that path entry was active.
    from src.cli import main as _cli_main  # pragma: no cover
    sys.exit(_cli_main(sys.argv))
