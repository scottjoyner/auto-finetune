# AF-PTE-001 — Fleet-local page-table adaptation

Status: structural qualification PASS; native execution and training HOLD.
Upstream: https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning (MIT).
Inspected upstream pte_module.py Git blob a5f3827c22262e28eb21f35c3172abd36618ff3f.
This is a new research lane, not a change to production training admission.

## Objective
Automate local learning, compression, evaluation and distribution of immutable-base
model adapters. Compare sparse page swaps to LoRA, random swaps, identity and
retrieval-only baselines. Prefer the simplest method that improves held-out tasks
within resource and safety bounds. No paid API or cloud training is required.

## Executed 2026-12-20
Fleet Commander x1-370: 4096-byte pages, AVX2/FMA/AVX512-BF16, max_map_count
1048576, GCC and Python present; MemAvailable 48942020 KiB, SwapFree 1316 KiB,
I/O full avg10 5.89%. Training is not admitted.
Validator: 15/15 structural cases (2 positive, 13 negative), both real upstream
adapters accepted after checking Git blob identity. No model loaded, no native
upstream code executed, no training or runtime mapping authorized.
- SQL: 23384 bytes, 2919 pairs, 5838 pages, SHA256 779c2139d6c2c10f3e240ba9c8c4ccb21448e62a50f60cb62cd0436e8aa76741
- Math: 18456 bytes, 2303 pairs, 4606 pages, SHA256 0a234f675ff69eeb90d9221824c4f630e03d83d48c566165485362b8c5a4f79f
Geometry declared by upstream: 4096 hidden, 12288 intermediate, eight layer slots
12,15,18,21,24,27,30,33. The format does not itself bind model identity or tensor names.

## Work packages and gates
1. AF-PTE-002: reviewed small isolated CPU native mmap proof. Own reserved
   mapping only, read-only backing, synthetic pages, no shell interpolation,
   bounded map count and byte budget. Exact parity vs explicit permutation,
   restore identity and unchanged SHA256. Test invalid input, concurrent reader
   quiescence and cleanup. Upstream open PR #4 identifies shell/cleanup concerns;
   do not execute unaudited upstream C.
2. AF-PTE-003: manifest with exact base model/tensor SHA256, architecture,
   dtype, endianness, dimensions, page layout, layer order, tokenizer and
   backend identity; pin data/license/split and trainer config. Reject mismatch.
3. AF-PTE-004: small BF16 Qwen3-0.6B geometry probe, then a single-layer
   differentiable swap experiment on an admitted local host. Three seeds,
   held-out task accuracy and NLL, general retention, wall time, peak RSS,
   VRAM, swap, energy if measured; compare identity/random/LoRA with matched
   data and compute budgets. Freeze originals; no unreviewed trace ingestion.
4. AF-PTE-005: expand to multi-layer model, held-out SQL JSON, arithmetic,
   tool-call structure and fleet engineering tasks. Separate by repository,
   time and task family; no near-duplicate train/eval leakage.
5. AF-PTE-006: runtime integration. CPU mmap and explicit-copy reference first;
   quantized GGUF, LFM3 and Qwen4 MoE need independent geometry and kernel proofs.
   GPU mappings are not assumed equivalent to Linux 4 KiB pages.
   Quiesce in-flight generation before switching; key KV caches by adapter digest.
6. AF-PTE-007: SensorGraph evidence and Strata retrieval, Magnitude ranking,
   Herdr admission, Hermes coordination and OpenCode implementation.
   Content-addressed receipts record all outcomes including HOLD/FAIL.
   Fleet Commander measures hardware; NAS stores approved immutable artifacts.
   AssistX can advertise adapter only after independent runtime qualification.

## Proposed initial success thresholds (not measured)
- Exact byte preservation, explicit reference parity and restore: zero mismatches.
- No unauthorized launch, malformed mapping, overlapping swap or stale lease.
- At least 90% of positive LoRA NLL gain, no more than 5 percentage points
  held-out task accuracy loss against LoRA, <=2% general perplexity regression.
  Evaluate absolute quality too; undefined/nonpositive baseline gains are HOLD.
- At least 10x smaller deployed artifact than matched LoRA, including manifest.
- Report p50/p95 attach, switch, decode and peak PSS; aim <=5% decode overhead
  versus unadapted model and publish VMA growth. Report training cost separately.
- Reject or retain as research if thresholds fail; never tune on held-out data.

## Placement
x1-370 CPU candidate, currently HOLD for training; X-Wing candidate for small
training only after existing stop-file, resident inference, memory and lease
gates pass. Destroyer/OptiPlex candidates for tiny CPU control tests only
after live resource/identity validation. R9700 candidate for training tensor
operations only after backend and lease qualification. No automatic placement
or new production service authorized by this document.

## Receipt contract
Model digest, tensor geometry, adapter digest, dataset digest, code commit,
host and resource admission receipt, seed, baseline metrics, candidate metrics,
peak resource use, elapsed time, bytes, verification outcome and reason.
No dispatch permission derived from historical evidence or hash integrity alone.
