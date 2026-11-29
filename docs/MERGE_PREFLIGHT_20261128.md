# Merge memory + resident-LLM preflight — November 28, 2026

`src merge` (post-training adapter fold into a standalone base checkpoint) now
runs a fail-closed preflight before any model import or filesystem side effect:

- `src.merge.preflight_merge()` refuses when `MemAvailable` from
  `/proc/meminfo` is below `MIN_MERGE_AVAILABLE_KIB` (16 GiB — the same
  conservative floor the xwing training admission gate enforces via
  `training_admission.MIN_KIB`). A merge loads the full base model in bf16 plus
  PEFT buffers, so it needs the same order of headroom as the training run it
  follows.
- On xwing it additionally reads the local model inventory (LM Studio
  `/api/v1/models` loopback) and refuses when the inventory is unusable or when
  an LLM is resident for inference (`resident_llm`). An idle embedding instance
  is harmless; an LLM that is loaded is not.
- The preflight never imports torch and fails closed on unreadable telemetry.

Denials raise `src.merge.MergePreflightError`; the CLI prints `[error] <reason>`
and exits 78 before any adapter merge work starts. (Training admission HOLD also
uses exit 78; the CLI message prefix keeps the two distinguishable in operator
logs.) Every denial (memory shortfall, resident LLM, or unusable telemetry)
states the required 16 GiB floor, the observed MemAvailable, and the next steps:
free memory, stop (unload) the resident LLM, or use xwing placement. The shared
formatter in `src/preflight_diagnostics.py` is used by both merge and quantize
so the wording cannot drift; it reports memory figures only, never hostnames,
model IDs, endpoint URLs or raw exception text.

## Merge device placement

`MERGE_DEVICE=cpu` selects the CPU merge path (`device_map=None`) for any base,
including LFM3. The default for LFM3 remains `device_map="auto"` (GPU placement,
faster merging). The two must not diverge: lease handling
(`src.locking.command_resources`) and `scripts/serve_lfm25.sh` treat
`MERGE_DEVICE=cpu` as a CPU merge, so the merge must honor it.

## Relationship to training admission

The merge preflight reuses the training-admission memory and inventory helpers
(`training_admission.read_mem_available_kib`, `read_model_inventory`,
`inventory_error`, `resident_llm`). Training admission itself is governed by the
stop-file, memory and resident-LLM gates; the operator-retired recovery latch
has been removed from the module. See `docs/XWING_TRAINING_ADMISSION_20261022.md`
and `docs/XWING_QWEN_DUAL_RECOVERY_HOLD_20261024.md`.

## Quantization uses the same gate

`src.quantize.preflight_quantize()` applies the same fail-closed checks before
either GPTQ or AWQ loads a model. It refuses with `QuantizePreflightError`; the
CLI prints `[error] <reason>` and exits 78. The tests in
`tests/test_quantize_preflight.py` use synthetic telemetry only.

## Unreadable host identity (2026-11-28)

After node x1-370 was lost in a failed hardware restart, the hostname lookup on
a host can fail or return blank. `socket.gethostname()` was previously called
outside every guard: merge/quantize either raised a raw traceback or silently
treated an unreadable name as "not xwing", skipping the resident-LLM inventory
check. Both preflights now use `training_admission.host_identity()` and fail
closed with the shared `telemetry_denial` wording: required host identity,
available `unreadable`, and remediation (restore the host or accelerator
(GPU/NPU) and its telemetry, or use xwing placement). Named non-xwing hosts,
including x1-370, keep the memory-only policy exactly as before; no new gate
was added.

Training admission uses the same helper: an unreadable hostname now returns a
`host_identity_unavailable` HOLD with the same actionable wording instead of a
traceback. All HOLD lines (CLI, direct `src.train.main`, and
`python -m src.training_admission`) append a required/available/remediation
detail derived from the unchanged reason code.

## Recovery latch removed

The operator-retired recovery latch has been deleted from
`src/training_admission.py` (no private latch constant or helper remains).
Training admission still follows the stop-file, memory and resident-LLM gates
unchanged; `tests/test_xwing_dual_recovery_latch.py` now guards against the
latch API being reintroduced while pinning those three gates.

## Tests

Synthetic regressions live in `tests/test_merge_preflight.py` (fake `/proc/meminfo`,
stubbed inventory, stubbed model loaders; no network, no GPU, no model load).
The admission workflow (`.github/workflows/xwing-training-admission.yml`) runs it
alongside `tests/test_training_admission.py`.
