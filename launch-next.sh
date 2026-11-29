#!/usr/bin/env bash
# launch-next.sh — hands-off chained finetune runner.
#
# Runs the next NOT-YET-DONE dataset from the queue, in order. Each run gets
# its own checkpoint dir + log. State lives in STATE_FILE so a reboot (or a
# crash) resumes at the right place instead of repeating finished runs.
#
# Usage:
#   ./launch-next.sh            # run ONE next dataset, then exit
#   ./launch-next.sh --loop     # keep launching the next dataset until queue empty
#   ./launch-next.sh --reset    # forget completion state (re-run everything)
#
# Env overrides:
#   TRAIN_BIN  python interpreter (default: finetune-venv)
#   STOP_FILE  touch this path to make the loop stop after the current run

set -u
REPO=/home/scott/git/auto-finetune
V=/media/scott/data/finetune-venv/bin
export PATH="$V:$PATH"
export PYTHONPATH="$REPO"

# First gate precedes --reset, scratch creation and any GPU liveness work.
if ! "$V/python" -m src.training_admission; then
  echo "[launch-next] startup admission HOLD." >&2
  exit 78
fi

# scratch on local data drive (off NFS / small root)
export HF_HOME=/media/scott/data/finetune-staging/hf-home
export TRANSFORMERS_CACHE=/media/scott/data/finetune-staging/hf-home
export HF_DATASETS_CACHE=/media/scott/data/finetune-staging/hf-home/datasets
# gfx1151 (Radeon 8050S) needs the override to match its actual arch; 11.0.0
# (the global default) produces hipErrorInvalidImage on every GPU kernel.
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export HIP_VISIBLE_DEVICES=0
export TORCH_HOME=/media/scott/data/finetune-staging/torch-home
export TMPDIR=/media/scott/data/finetune-staging/tmp
export TEMP=/media/scott/data/finetune-staging/tmp
export TMP=/media/scott/data/finetune-staging/tmp
mkdir -p "$TMPDIR" "$HF_HOME" "$TORCH_HOME"

STATE_FILE=/media/scott/data/finetune-staging/launch-next.state
STOP_FILE=/media/scott/data/finetune-staging/launch-next.stop
LOGD=/media/scott/data/finetune-staging/logs
mkdir -p "$LOGD"

# Queue: "label:output_name:done_marker"  (Hermes already DONE — commented out)
QUEUE=(
  "ssd:toolcall-v5-3b-ssd:done-ssd"
  "nas5-main:toolcall-v5-3b-nas5-main:done-nas5-main"
  "nas5-20260717:toolcall-v5-3b-nas5-20260717:done-nas5-20260717"
  "opencode-all:toolcall-v5-3b-opencode-all:done-opencode-all"
  "opencode-portfolio:toolcall-v5-3b-opencode-portfolio:done-opencode-portfolio"
  "hermes-reasoning:toolcall-v5-3b-hermes-reasoning:done-hermes-reasoning"
  "combined:toolcall-v5-3b-combined:done-combined"
  # cron-filtered corpus rebuild (2026-08-23): fresh eval-split partition,
  # retrained on the deduplicated combined corpus
  "combined:toolcall-v5-3b-combined-r2:done-combined-r2"
  # LFM2.5-Base SFT on the same corpus rewritten into LFM-native tool dialect
  # (scripts/make_lfm25_sft.py). Small base: tighter seq window.
  "lfm-combined:lfm2.5-1.2b-sft-r1:done-lfm25-sft-r1:TRAIN_MODEL_NAME=/media/scott/data/finetune-staging/models/LFM2.5-1.2B-Base,TRAIN_MAX_SEQ_LENGTH=4096,LFM_CONV_FALLBACK=force"
  # A/B experiment: same corpus on Thinking-Instruct — does SFT teach its
  # reasoning loops to converge on tool calls? (probed non-convergent stock)
  "lfm-combined:lfm2.5-thinking-sft-r1:done-lfm25-sft-think-r1:TRAIN_MODEL_NAME=/media/scott/data/finetune-staging/models/LFM2.5-Thinking-Instruct,TRAIN_MAX_SEQ_LENGTH=4096,LFM_CONV_FALLBACK=force"
  # 7-9B class on 4-bit bitsandbytes (RUNBOOK §10) on the MIXED corpus
  # (train.mixed.jsonl = combined tool corpus + 35% no_robots general).
  # Rationale: LFM r1 showdown showed pure tool-dialect SFT regresses task
  # completion (stock 21% vs finetuned 0%, loops without converging);
  # general-data mixing is the anti-overfit countermeasure.
  #
  # 2026-10-05 history: qwen3-8b-sft-r1 was first skipped by request and Ornith
  # promoted in its place. Ornith then turned out to be untrainable here (see
  # below), so this entry is re-enabled and now runs FIRST, ahead of Ornith, and
  # is where the master is actually produced.
  #
  # The first attempt at this run trained on datasets/train.mixed.jsonl, which
  # contains all 49 held-out benchmark sessions, and was abandoned at step
  # 938/1886. That output is preserved as
  # outputs/checkpoints/qwen3-8b-sft-r1-ABORTED-contaminated (27 checkpoints,
  # 5.6G) -- kept, not deleted, in case the decision is revisited. It is NOT
  # resumed: there is no resume path in train.py, and its adapter has ~938 steps
  # of benchmark text baked in, which would make any later eval meaningless.
  #
  # This run trains on the held-out-excluded partition at
  # data/future-runs/mixed-seed42/ (20163 rows / 1450 sessions, verified clean
  # against both the provenance and the content-level audit). src.train refuses
  # the raw datasets/train.mixed.jsonl, so this is required.
  #
  # BLOCKED as of 2026-10-05: Ornith-1.5-9B cannot be quantized on this GPU.
  # bitsandbytes fails with `hipErrorInvalidImage` ("device kernel image is
  # invalid") quantizing the Qwen3_5 `linear_attn.in_proj_*` weights, on this
  # Radeon 8050S (rocminfo: gfx1100). Reproduced across transformers 5.17.0 and
  # 5.18.0, bitsandbytes 0.50.1 and 0.50.2, and both nf4-4bit and int8. bf16
  # loads fine but needs ~18GB against 15.31GB of GPU memory. So this is a
  # ROCm kernel-availability problem, not a config or version issue, and no
  # amount of retrying here will clear it. Left in the queue, uncommented, so it
  # runs as soon as bitsandbytes ships gfx1100 kernels for these shapes.
  #
  # Note for whoever retries: a failed load leaves the python process ALIVE in
  # teardown holding ~12GB of VRAM, so the next attempt dies with a misleading
  # CUDA OOM that reports 0 bytes allocated by PyTorch. Check `rocm-smi
  # --showpids` and kill the stale pid before each retry.
  #
  # Ornith is `Qwen3_5ForConditionalGeneration`, which needs transformers>=5 --
  # the venv is now on 5.18.0 (was 4.57.6). That required fixing kernels/__init__.py,
  # which shadowed the HuggingFace `kernels` package and broke `import transformers`
  # once 5.x started probing for it.
  #
  # This run trains on the BENCHMARK-HELD-OUT partition at
  # data/future-runs/mixed-seed42/, not the raw datasets/train.mixed.jsonl.
  # The raw file contains all 49 held-out eval sessions; src.train refuses it
  # (rc=3, "REFUSING: ... contains held-out benchmark sessions"), and a master
  # merged from it would have made every later eval meaningless.
  "mixed:qwen3-8b-sft-r1:done-qwen38b-sft-r1:TRAIN_MODEL_NAME=/media/scott/data/finetune-staging/models/Qwen3-8B,TRAIN_MAX_SEQ_LENGTH=4096,TRAIN_LOAD_4BIT=1:MERGE=1"
  # Ornith stays queued behind it: it will pick up automatically if bitsandbytes
  # ever ships gfx1100 kernels for the Qwen3_5 linear_attn weights.
  "mixed:ornith15-9b-sft-r1:done-ornith15b-sft-r1:TRAIN_MODEL_NAME=/media/scott/data/finetune-staging/models/Ornith-1.5-9B,TRAIN_MAX_SEQ_LENGTH=4096,TRAIN_LOAD_4BIT=1:MERGE=1"
  # LFM3-1.7B SFT on the same held-out-excluded mixed corpus. bf16 (no 4-bit;
  # 1.7B fits on 15GB VRAM). Runs after ornith; blocked by training_admission
  # until the recovery latch is promoted and GPU headroom is available.
  "lfm3-mixed:lfm3-1.7b-sft-r1:done-lfm3-sft-r1:TRAIN_MODEL_NAME=/media/scott/data/finetune-staging/models/LFM3-1.7B,TRAIN_MAX_SEQ_LENGTH=4096,TRAIN_LOAD_4BIT=0:MERGE=1"
  # LFM3-1.7B SFT on the LFM3-native tool dialect (make_lfm3_sft).
  "lfm3-combined:lfm3-1.7b-sft-r2:done-lfm3-sft-r2:TRAIN_MODEL_NAME=/media/scott/data/finetune-staging/models/LFM3-1.7B,TRAIN_MAX_SEQ_LENGTH=4096,TRAIN_LOAD_4BIT=0:MERGE=1"
  # comparison-only (low priority) — uncomment to include
  # "nas5-old-broken:toolcall-v5-3b-nas5-old-broken:done-nas5-old-broken"
  # "nas5-recover-old:toolcall-v5-3b-nas5-recover-old:done-nas5-recover-old"
)

# each run gets its own output_dir via env so config.yaml doesn't need editing
OUT_BASE=/media/scott/data/finetune-staging/outputs/checkpoints

if [ "${1:-}" = "--reset" ]; then
  rm -f "$STATE_FILE"; echo "state reset"
fi
LOOP=0
if [ "${1:-}" = "--loop" ]; then LOOP=1; fi

# GPU pre-flight check: confirm the ROCm device is visible and a tiny matmul
# works. This catches the "amdgpu not modprobed / /dev/kfd missing" cold-boot
# case. It is intentionally lightweight — the real health signal is the actual
# training run (which we verify separately). Non-fatal by policy: the probe had
# a bash quirk that caused false negatives, so a failure must never become a
# new gate. It must, however, never be silent: the diagnostic states what is
# required, what was observed and how to remediate.
gpu_ok() {
  GPU_PROBE_DETAIL=$("$V/python" - <<'PY' 2>&1
import sys
try:
    import torch
except Exception as exc:
    print(f"torch import failed ({type(exc).__name__})", file=sys.stderr)
    sys.exit(1)
try:
    visible = torch.cuda.is_available()
except Exception as exc:
    print(f"device probe failed ({type(exc).__name__})", file=sys.stderr)
    sys.exit(1)
if not visible:
    print("no CUDA/ROCm accelerator visible to torch", file=sys.stderr)
    sys.exit(1)
try:
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    (x @ x).cpu()
except Exception as exc:
    print(f"accelerator matmul failed ({type(exc).__name__})", file=sys.stderr)
    sys.exit(1)
PY
  )
  return $?
}

while true; do
  # pick next undone item
  # Entry format: label:out_name:done_marker[:KEY=VAL,KEY=VAL[:MERGE=1]]
  # MERGE=1 merges the LoRA adapter into a standalone full-weight master after a
  # successful run, so the result loads without peft.
  NEXT=""
  for item in "${QUEUE[@]}"; do
    IFS=':' read -r -a parts <<< "$item"
    label="${parts[0]}"; out="${parts[1]}"; marker="${parts[2]}"
    runenv="${parts[3]:-}"; post="${parts[4]:-}"
    if [ ! -f "$STATE_FILE" ] || ! grep -qx "$marker" "$STATE_FILE" 2>/dev/null; then
      NEXT="$label|$out|$marker|$runenv|$post"; break
    fi
  done

  if [ -z "$NEXT" ]; then
    echo "[launch-next] queue empty — all datasets done."
    exit 0
  fi

  label="${NEXT%%|*}"; rest="${NEXT#*|}"; out="${rest%%|*}"; rest="${rest#*|}"
  marker="${rest%%|*}"; rest="${rest#*|}"
  runenv="${rest%%|*}"; post="${rest#*|}"

  # stop file check
  if [ -f "$STOP_FILE" ]; then
    echo "[launch-next] STOP_FILE present — halting before $label."
    exit 0
  fi

  # Refuse to begin a training run if inference owns available headroom.
  if ! "$V/python" -m src.training_admission; then
    echo "[launch-next] admission HOLD; preserving queue state." >&2
    exit 78
  fi

  # GPU liveness probe (diagnostic-only, NOT a gate): runs a tiny matmul to
  # confirm the ROCm runtime isn't wedged. A missing/wedged GPU or NPU now
  # produces an explicit required/available/remediation diagnostic instead of
  # a swallowed stderr traceback. Gate semantics are unchanged: we warn and
  # continue, because the probe's bash env handling is fragile and false
  # negatives must not stop a legitimately admitted queue.
  if ! gpu_ok; then
    echo "[launch-next] WARNING: GPU/NPU probe FAILED: required a visible accelerator with a working bf16 matmul; available: ${GPU_PROBE_DETAIL:-unreadable}; remediation: check 'rocm-smi', restore the GPU/NPU device or use xwing placement. Continuing (diagnostic-only probe; admission gate unchanged)."
  else
    echo "[launch-next] GPU/NPU liveness probe OK."
  fi

  LOG="$LOGD/train-$out.log"
  export TRAIN_OUTPUT_DIR="$OUT_BASE/$out"
  mkdir -p "$TRAIN_OUTPUT_DIR"

  # Prefer the held-out-excluded partition built by `eval-split --label=<x>`
  # (future-runs/<label>-seed42/datasets). Training on the raw dataset file
  # would contaminate every later eval with rows it was scored on.
  FR_DATADIR="/media/scott/data/finetune-staging/data/future-runs/${label}-seed42/datasets"
  if [ -f "$FR_DATADIR/train.${label}.jsonl" ]; then
    export TRAIN_DATASET_DIR="$FR_DATADIR"
    echo "[launch-next] dataset: held-out-excluded partition ($FR_DATADIR)"
  else
    unset TRAIN_DATASET_DIR
    echo "[launch-next] dataset: raw (no eval-split partition found — run eval-split to avoid contamination)"
  fi

  echo "[launch-next] starting dataset=$label  -> $out  (log: $LOG)"
  echo "[launch-next] $(date)"

  # Optional per-run env overrides from the queue entry (4th colon field).
  if [ -n "$runenv" ]; then
    IFS=',' read -r -a _kvps <<< "$runenv"
    for _kv in "${_kvps[@]}"; do
      export "${_kv?}"
      echo "[launch-next] override: $_kv"
    done
  fi

  # train reads output_dir from TRAIN_OUTPUT_DIR env if set.
  # Launch as a plain background job of THIS shell (NOT setsid) so `wait`
  # actually blocks until training completes. Only one dataset trains at a
  # time. The whole launch-next.sh is itself started under `setsid` by the
  # caller, so it survives the launching tool session ending.
  # -u: stdout is block-buffered when redirected to a log file, so a run that
  # dies mid-flight loses every buffered line and the log ends at the last
  # flush -- which makes an unexplained death impossible to place.
  "$V/python" -u -m src.cli train --label="$label" \
    > "$LOG" 2>&1 < /dev/null &
  TRAIN_PID=$!
  echo "[launch-next] train pid=$TRAIN_PID"

  # Block until this run finishes, then record state and proceed.
  wait "$TRAIN_PID"
  RC=$?

  if [ $RC -eq 0 ]; then
    echo "$marker" >> "$STATE_FILE"
    echo "[launch-next] $label finished OK (rc=$RC)."
    case "$post" in
      *MERGE=1*)
        # TRAIN_OUTPUT_DIR and TRAIN_MODEL_NAME are still exported here, which is
        # exactly what `cli merge` reads, so the master inherits the run's base.
        MERGED_OUT="$OUT_BASE/${out}-master"
        echo "[launch-next] merging adapter into master: $MERGED_OUT"
        if TRAIN_MERGED_OUT="$MERGED_OUT" "$V/python" -m src.cli merge --label="$label"; then
          echo "[launch-next] master written: $MERGED_OUT"
          echo "$marker-master" >> "$STATE_FILE"
        else
          echo "[launch-next] MERGE FAILED for $out (rc=$?) — master not written"
        fi
        ;;
    esac
  else
    echo "[launch-next] $label FAILED (rc=$RC) — stopping. See $LOG"
    exit $RC
  fi

  # Scope per-run overrides: clear anything set by this entry.
  if [ -n "$runenv" ]; then
    IFS=',' read -r -a _kvps <<< "$runenv"
    for _kv in "${_kvps[@]}"; do unset "${_kv%%=*}"; done
  fi

  [ "$LOOP" -eq 1 ] || break
  # tiny pause so a crash loop can't spin instantly
  sleep 5
done
