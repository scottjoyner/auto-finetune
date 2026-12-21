# AF-PTE-001 — Fleet-local page-table adaptation

Status: structural qualification and bounded native primitive PASS; fixture identity binding, synthetic learning and noisy adaptation tournament PASS; real checkpoint metadata and bounded real-weight remapping PASS; model training and serving HOLD.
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

## Progress checkpoint — AF-PTE-003 (2026-12-20)
- AF-PTE-001: 15 structural controls and both upstream adapters qualified.
- AF-PTE-002: 36/36 native synthetic page transitions, reference GEMV and
  independent-view comparisons; eight malformed adapters rejected. Receipt:
  receipts/AF-PTE-002.json. Concurrency, failure injection and real model remain HOLD.
- AF-PTE-003: content-bound synthetic manifest prototype, 25/25 controls
  (one positive, 24 negative); two tensor payloads independently checked
  against ordered base backing. Code commit 4ccd6c2c47c26fc7c64b6cae5b3f3693fb82dd39.
  Manifest SHA256 034d68b211a26c34454e7bc2d0a7c2c40864c444fd970835ff0fefea02881d9d.
  Fixture base SHA256 33010ffebf0ef4df324128a96992420b684b4dd0a1212922c8a489f2e2b162f5.
  Fixture adapter SHA256 341774737f75121d37221e603e2486c6f23287bcce48b1dc21c23fce80a18d16.
  Real-model binding NOT verified. The prototype deliberately rejects production
  scope and non-fixture architecture; a pinned safetensors extractor, full model
  manifest and independent custody are prerequisites to real-model use.
- Current preflight on x1-370: available 48771972 KiB, free swap 5184 KiB,
  full I/O PSI avg10 0.21%. No BF16 Qwen checkpoint found in the limited
  local directory inspection. Do not infer fleet-wide model absence.

## Agent execution objective — local-first
Hermes should coordinate bounded research work; OpenCode implements one
qualified slice at a time. Herdr must independently admit placement, without
treating this objective or a historical PASS as a lease. Fleet Commander
captures resource and host evidence. Magnitude ranks experiments by
held-out improvement, artifact size, measured compute cost and uncertainty;
Strata returns provenance-linked next actions; SensorGraph records immutable
experiment outcomes. Do not publish private trace contents to GitHub.
The next useful experiment is a tiny learned swap search with a fixed training
split, sealed held-out split and identity/random/low-rank baselines; do not
load a full model on x1-370 while training admission remains HOLD.
Local-first means no external training service, not unrestricted host usage.

## Progress checkpoint — AF-PTE-004 (2026-12-20)
Executed synthetic learning on x1-370: three seeds, three task families, 239
candidate permutations per family, 576 held-out examples, five methods.
Source 58ba96cee4b2456e62a5d3e1eef5e84900681a42; raw receipt
receipts/AF-PTE-004.json. Pure swaps recover the swap task exactly; rank-one
fits the rank-one task exactly; hybrid fits all three within numerical error.
The pure PTE payload is 48 bytes on the swap task; dense FP32 rank-one
payload is 8224 bytes, or 96 bytes on the known 16-dimensional active subspace
(before indices/manifests). Do not extrapolate these ratios to LLMs.
The synthetic training probes identify every active coordinate and the targets
are deliberately constructed from the candidate families. Held-out inputs
test interpolation, not out-of-distribution generalization. The hybrid has
a larger search/fit budget; no equal-compute claim is made.
The next step is a budget-matched, noisy/incomplete-data comparison with a
separate validation split and an independently pinned final test set, followed
by a real small-model experiment on an independently admitted node.
Read-only model inventory located /nas/models/Qwen4-35B-A3B-BF16; directory
presence is not model completeness, compatibility or identity verification.
No full model loaded. Preflight swap free 5392 KiB and I/O full avg10 3.49%;
full-model training remains HOLD.

## Progress checkpoint — AF-PTE-005 (2026-12-20)
Executed noisy underdetermined synthetic tournament on x1-370. Source commit
a69b5783bf72821f34d1e53e7563b5ddcc97b83b; receipt
receipts/AF-PTE-005.json (commit 2cd43e42e1b48f86df1f10a1504b097cb48d0544).
Three seeds, four target families, 12 cases, 8 noisy training inputs per case,
24 validation inputs, 64 test inputs and 64 shifted test inputs. Three learned
methods each receive 120 train objective evaluations and five validation
shortlist evaluations; gradient computations differ, so equal FLOPs is not
claimed. Selection is validation-only; split hashes are recorded but not held
by an independent custodian. Selected PTE 6, rank-one 4, hybrid 2; improved
over identity in 12/12 test cases and 12/12 shifted test cases.
Hybrid does not consistently dominate. Measured total 0.609 s, peak RSS
19068 KiB. Mean fit seconds PTE .00906, rank-one .01744, hybrid .01428.
No LLM training, runtime attach, deployment or autonomous dispatch.
Preflight free swap 5008 KiB, available 48544860 KiB, full I/O PSI avg10 1.31%.
Full model training HOLD. Read-only inventory observed Qwen4 BF16 config
and shard names under NAS; completeness and model geometry remain unverified.

## Next executable research assignment — AF-PTE-006
Hermes coordinates a single bounded task with OpenCode: inspect safetensors
metadata and inventory existing small BF16 checkpoints without loading tensors,
fetching weights or executing model-provided Python. Pin checkpoint revision,
tokenizer, tensor layout and license; record host-local inventory evidence.
Prefer a small Qwen3-compatible BF16 model. If none exists, record HOLD and
prepare a storage/compute admission request, not a silent download.
Before real training, independently qualify placement via Herdr, including
existing stop files, resident inference, memory/swap/PSI, capacity and lease.
Use three seeds, fixed train/validation/test split digests, comparable measured
compute budgets, identity/random/LoRA/PTE/hybrid, general retention and task
accuracy. Model quality failures remain research evidence; no promotion.
Magnitude should select via validation quality and measured cost, with
identity as a fallback. Strata and SensorGraph consume receipts read-only until
native ingestion and production promotion gates are separately verified.

## Progress checkpoint — AF-PTE-006/007 (2026-12-20)
Local inventory discovered RefinedToolCallV5-3b (Qwen2, BF16, 6,171,927,112
bytes), K2-Horizon-3.7B, Agnes-3.0-Flash, and Qwen4-35B-A3B-BF16.
The Qwen2 candidate has 36 gate tensors of shape [11008,2048], one 4096-byte
row per page. All 434 header entries have contiguous, exact payload coverage;
10/10 metadata controls passed. Header and tokenizer digests are recorded.
Actual gate file offsets modulo 4096 are 584,1608,2632,3656; direct row
remapping from the original safetensors file is not possible with this layout.
AF-PTE-006 receipt: receipts/AF-PTE-006.json, commit 2c4c4912e72049dd88edb4f6ab7ea7b8a0708c01.
AF-PTE-007: 64 KiB read-only slice of layer 12, sealed aligned memfd, three
virtual views, 24/24 byte, scalar GEMV and isolation comparisons, exact restore.
Median 27.863 us; p95 49.874 us. Original slice and source file stat unchanged;
full checkpoint payload hash not verified. No zero-copy checkpoint loading,
no training, no serving and no production dispatch. Source and receipt at
commit c1337410cc8184ab86b631c89197b89c5f851d57.
Qwen4 index names match 33/33 shard filenames; no payload completeness claim.
Preflight free swap 5016 KiB, available 48837636 KiB, full I/O PSI avg10 1.84%.
Qwen2 license file absent in inspected directory; provenance and revision
must be independently established before real training or redistribution.

## Next executable research assignment — AF-PTE-008
Qualify an aligned backing format with streaming source identity verification
and an immutable tensor manifest. First test bounded fixtures, including
truncated files, mismatched offsets, stale manifests, write attempts, rollback
and concurrent readers. Measure backing duplication cost and shared PSS.
Do not materialize all 36 gate tensors (1,623,195,648 bytes) or hash the full
checkpoint during resource HOLD. Then, on an admitted node with verified
checkpoint provenance, qualify a single layer learned adapter using a small
local corpus and untouched validation/test partitions. Compare base/random,
PTE, LoRA and hybrid with actual CPU/GPU cost and independent quality evidence.
No deployment, automatic retraining or Herdr lease inferred from these receipts.

## Progress checkpoint — AF-PTE-008 (2026-12-20)
Executed immutable aligned backing and concurrent switching on x1-370.
Source 6dacd4f4858e2ec5ecbc46547bb8245764c29e4d; receipt
receipts/AF-PTE-008.json at 5c7a55bcc840e3387d813f475b2d51ccc80991e5.
64 KiB synthetic aligned backing extracted from a sealed, unaligned 66,317-byte
source, streaming source digest and pinned manifest verified. Ten negative
controls, 60 successful switches, 556 reader digest checks, zero torn reads,
99 contention holds, one deterministic busy-reader HOLD, injected partial
staging rollback and exact restoration PASS. Four virtual views: 256 KiB RSS,
64 KiB PSS, zero private dirty KiB, 256 KiB shared dirty accounting, 19 VMAs.
Memory accounting covers backing VMAs only, not source or process overhead.
The lock serializes local reads/publication; no distributed lease or
cross-process serving qualification. Fixture only, not a production loader.
Free swap 7588 KiB, available 48490904 KiB, full I/O PSI avg10 2.20%.
Full-model training HOLD; do not infer admission from this primitive proof.

## Next assignment — AF-PTE-009
Before real model training, establish checkpoint provenance, license and
independent payload identity on an admitted node; do not hash or duplicate
the full NAS checkpoint during resource HOLD. Qualify a bounded real-tensor
learning experiment (not LLM fine-tuning) using immutable local rows,
train/validation/test separation, matched measured budgets and adapter export
plus native replay. Record all losses and resource usage. In parallel,
qualify cross-process sharing and reader fencing separately; local locking is
not a Herdr lease. Hermes/OpenCode assignment requires independent admission.

## Progress checkpoint — AF-PTE-009 (2026-12-20)
Executed bounded learning over pinned real BF16 rows from RefinedToolCallV5-3b
layer 12 on x1-370. Source f9dbb7df111b15a49baf065eb821dd8ebd9c129f;
receipt receipts/AF-PTE-009.json at bbc58571d21fbea79e15d8a6505ac9109ffba765.
Three seeds, three constructed teacher families, nine cases, 16 rows x 2048
columns (32 active columns per seed), 16 noisy training, 16 validation, 32
test inputs per case. 239 PTE candidates; 120 gradient steps for rank-one
fits. Budgets are not equal in FLOPs or time. Pure swaps recovered 3/3.
Nine slice-only adapter payload instances exported; 36/36 native scalar GEMV
replays exact; original slice unchanged. Initial test failed due to list
versus tuple comparison, corrected without loosening numerical equality.
Validation selection improved on base in 7/9 cases; rank-one residual fit
was ineffective at this scale. Preserve negative evidence. 2.256 s,
peak RSS 24604 KiB. No language-model training, full checkpoint identity,
independent dataset custody, distributed lease or production dispatch.
Free swap 7612 KiB, available 45614912 KiB, full I/O PSI avg10 1.55%;
full-model training remains HOLD.

## Next assignment — AF-PTE-010
Improve residual optimizer conditioning using training-only scale estimates
or a regularized closed-form low-rank fit; compare against gradient baseline
under measured cost, with validation-only minimum improvement and base
fallback. Independently replay adapter receipts and reject scope mismatch
(slice-only is not full checkpoint compatibility). Prepare a read-only
experiment registry/selection contract for Magnitude, Strata and SensorGraph,
with content-addressed receipts and explicit HOLD on missing admission.
Actual model training requires independently established checkpoint license,
provenance, full identity, and Herdr resource admission. Do not publish model
weights or private training traces. No autonomous dispatch or deployment.

## Progress checkpoint — AF-PTE-010 (2026-12-20)
Executed conditioned residual learning over AF-PTE-009's pinned real slice.
Source 30e6b6f54e5316dce9d911f07e278db679d0fa33; receipt
receipts/AF-PTE-010.json at 3f0b578c377667c0b11c38499d6192a6e302f52b.
Train-only residual principal direction, dual ridge systems (four fixed
regularization candidates), validation selection. Reconciled 9/9 previous
cases and 27/27 split digests; base/random/PTE test and validation losses
exactly match baseline; 36/36 native replay; 9/9 policy controls.
Mean rank-one fit 57.904 -> 5.396 ms; hybrid residual-only fit 57.298 ->
5.355 ms; rank-one target mean rank-one MSE .000807804 -> .000364002;
hybrid target mean hybrid MSE .000598147 -> .000409831. Pure swap PTE
remains exact; adding a fitted residual slightly worsens its near-zero loss.
Validation-only postprocessing excludes random as a deployment candidate,
requires >=5% relative and >=1e-8 absolute improvement, otherwise identity.
Selected PTE 3, rank-one 1, hybrid 5; 9/9 selected test losses below base.
These are retrospective comparisons on reused synthetic teacher splits,
not a fresh independently sequestered benchmark; no generalization or
equal-compute claim. Policy postprocessing uses validation metrics only,
but occurs after fixture test scoring; a production selector must commit
its decision before independent test access. Thresholds are experimental.
No real LLM training or execution authority. Peak RSS 24336 KiB,
elapsed 1.468 s; free swap 14596 KiB, full I/O PSI avg10 7.15%;
full model training HOLD. No checkpoint payload custody change.

## Next assignment — AF-PTE-011
Implement a bounded read-only experiment registry and independent consumer.
Pin receipt content and source revisions; distinguish observed, verified,
HOLD, failed and unknown. Validate case uniqueness, scope, model and slice
identity, adapter payload digest, split identity, metric finiteness and
selection policy; reject duplicate/conflicting evidence and promotion of
slice-only adapters. Output provenance-linked strategy recommendations for
Magnitude/Strata/SensorGraph with executionPermission=false. Then independently
qualify fresh evaluation seeds and commit candidate selection before final
test release. Do not claim native graph ingestion or Herdr admission absent
actual receipts. Real model training remains gated by license/provenance,
full payload verification and fresh placement admission.

## Progress checkpoint — AF-PTE-011 (2026-12-20)
Executed independent read-only receipt consumer on x1-370, without importing
trainers or reading model weights. Source d10257b63edd685c468b76d784921e0e5bffd197;
receipt receipts/AF-PTE-011.json at 7628a55cab1953a837ece2b8b478938e4e785a60.
Two fixed Git blob pins and source revisions verified; 18 case observations,
27 split reconciliations, two positive and 28 negative controls. Deterministic
20-node/19-edge projection, digest
d23c3d82833e44ac033288e8d3977369789b0efac95dee3df10892c51b2529d7.
Retains two prior non-improving cases and nine current improving cases.
Research recommendations PTE 3, rank-one 1, hybrid 5. The PTE payload identity
is not the selected residual/hybrid artifact identity; no selected composite
adapter artifact is verified. Pins are not signatures or independent dataset
custody. Graph projection only, no native graph ingestion, fresh model
execution, Herdr lease, or production promotion. Free swap 15516 KiB,
available memory 43301168 KiB, full I/O PSI avg10 1.58%; training HOLD.

## Next assignment — AF-PTE-012
Build a fresh evaluation protocol with train/validation selection separated
from final test generation and release; pin the candidate artifact and
selection receipt before evaluation. Use new deterministic seeds and an
independent evaluator, preserve identity fallback, report all outcomes.
Separately map the registry projection into the native SensorGraph journal
in a bounded disposable namespace only after schema and resource admission;
test idempotency, readback, conflicting receipts and provenance retrieval.
Do not claim independent custody if evaluator and trainer share trust.
Full language model training remains gated by verified checkpoint identity,
provenance/license and current independent Herdr placement authorization.

## Progress checkpoint — AF-PTE-012 (2026-12-20)
Executed fresh-seed selection and challenge evaluation on x1-370.
Source 8bb909b739fee3b58cc98984953f5507f36e923d; selection receipt
3876a9ae1720b65548d432da0ac8dadc584a12d6, remotely verified before
final challenge generation in a separate process. Evidence
receipts/AF-PTE-012.json at 2e0b883dfdb8c968f17682966cfd1f3461e86507.
Three new seeds, four constructed teacher families, 12 cases, 1,152 final
examples. Selected PTE 3, hybrid 6, identity 3. Nine improved, three unchanged,
zero regressed; pure swap loss zero in all three cases. Complete selected
candidate artifacts retained in local scratch, bundle SHA256
33657b479c84da7226167b481e4e54d8b9fe46592d2b2bdd83132798b231b914.
Only hashes and metrics published, not residual coefficient payloads.
Initial selection attempt stopped before remote commitment due to a restrictive
temporary path check; rerun accepted the actual Fleet Commander scratch path.
No first-attempt final test generated. Challenge depends on selection commit;
shared trainer/evaluator trust and constructed targets mean no independent
custody, external evaluator or LLM generalization claim.
Native SensorGraph candidate executable inspected; its hard-coded lifecycle
schema is incompatible with this registry. Native ingestion not executed.
Free swap 15140 KiB, available 48621696 KiB, full I/O PSI avg10 2.25%.
Full model training HOLD. No production authorization.

## Next assignment — AF-PTE-013
Implement a purpose-built native SensorGraph journal adapter for the AF-PTE-011
projection and AF-PTE-012 selection/evaluation receipts. Use only a bounded
disposable namespace after independent resource admission; no production
journal writes. Verify exact provenance readback, repeated receipt idempotency,
conflicting content rejection and restart parity. Existing lifecycle executable
must not be repurposed by mislabeling nodes. If no admitted native build or
appropriate executable exists, preserve HOLD and prepare the minimal Rust
integration/test patch. Separately establish checkpoint provenance/license,
full payload identity and placement for actual small-model training.

## Progress checkpoint — AF-PTE-013 (2026-12-20)
Fleet-local read-only projection of the pinned AF-PTE-011 registry and
AF-PTE-012 selection/evaluation receipts: 34 nodes, 44 relationships, 12 fresh
cases, 14/14 negative controls. Source 10849232714bc906fa5c1e41aa0df13044ba7638;
receipt e7a4ca3934fefcb12aff1a76b86c1c8517252c31.
Canonical projection SHA256
07ab10d09bbb699a6a483adc631f2428ee91cf0149889d8e9568b62c1f2b596f.
The native Rust harness dfda774758e59ac29a61574207f28a5bb1aaef56 targets
SensorGraft JournalDatabase single-node/single-edge mutation API observed
at checkout 646de304b7b2f808c7c8518d8f74b17e23aeef8a. Adds one exact-byte
projection envelope node and four receipt links (planned 35 nodes/48 edges).
Designed for temporary journals only, exact readback, prefix resume,
idempotent duplicate handling, conflict rejection and provenance query.
Not compiled or executed: no independent native build admission located.
Cached Rust artifacts exist but source identity and admission are not
established; no native graph writes, production writes or deployment.
Preflight available 48444212 KiB, swap free 19416 KiB, full I/O PSI avg10
1.43%. Full-model training remains HOLD.

## Next assignment — AF-PTE-014
Obtain independent bounded native build admission. In an isolated clean
SensorGraft checkout, place native_journal_harness.rs under examples and
generate the exact projection with native_journal_projection.py from the
three pinned receipts. Compile offline against verified dependencies and
execute only the disposable journal harness. Record actual revision counts,
query and restart parity, rejected conflicts, elapsed time and peak RSS.
If build admission is absent, retain HOLD. The historical checkout is dirty
with unrelated untracked files; do not touch them. After native qualification,
expose a read-only Magnitude/Strata consumer. Model training remains gated
by license, provenance, payload identity and resource placement.

## Progress checkpoint — AF-PTE-014 (2026-12-20)
Read-only graph provenance consumer executed on x1-370. Source
e6ee276f3db0ce968b117f01dd2bd1bec5cc2581; evidence
receipts/AF-PTE-014.json at a528bf7b17e28eba19902d97e92b4e3244fbb2da.
Pinned AF-PTE-013 projection: 34 nodes, 44 edges, 12 fresh case queries,
36 case provenance link checks, 17/17 negative controls. Preserves nine
improved and three unchanged cases. Research strategies hybrid 6, PTE 3,
identity 3. This is a projection consumer, not native graph query execution.
Cached SensorGraft source compared with current checkout: 23/23 tracked
src/Cargo files matched, 228531 source bytes. Cached library provenance
and compiler admission remain unverified. No native compilation performed.
Observed free swap 32148 KiB vs documented Herdr new-session reserve
2097152 KiB (deficit 2065004 KiB). This reserve is not by itself a native
build lease; independent build admission is still required. Available
memory 48392160 KiB, full I/O PSI avg10 2.36%. Destroyer/X-Wing strict SSH
witnesses rejected local SSH configuration ownership/permissions; no bypass.
No production changes, native journal writes, full model training or dispatch.

## Next assignment — AF-PTE-015
Keep native journal qualification pending until a verified build placement
is available. Resolve SSH configuration through the authorized host operator
and obtain a fresh, independently admitted bounded build lease; do not
change swap or SSH policy merely to satisfy this research task. In an
isolated checkout execute the existing Rust harness against the pinned
projection. Independently validate cached artifact provenance if reused.
While native build is held, advance read-only checkpoint provenance and
license discovery and prepare a cost-bounded local model training plan.
No actual training without full model identity and independent admission.

## Progress checkpoint — AF-PTE-015 (2026-12-20)
Located upstream RefinedNeuro/RefinedToolCallV5-3b revision
9700aa2067ce6e0e688e5547075033ac72d88c31; model card declares Apache-2.0.
Published LFS weight pointer size 6171927112 bytes matches current NAS stat
and AF-PTE-006. Expected weight SHA256
1e64a0fc8121c4aa9d2110318280ecad3916513c6a64f8035b8a64ba65911a52.
Published tokenizer SHA256 matches historical AF-PTE-006 measurement
b17e16899b7fab7e695509f84bac5f10ed12804f0a590e935941e5af7f092f7f;
not freshly rehashed. Local config matches AF-PTE-006 digest but reports
Transformers 5.14.1; upstream config page reports 5.7.0. Config byte identity
and local license text are unresolved. Do not assert complete provenance.
Executed read-only planner on x1-370, nine controls; source
2f4c97bfa8fe7328dd1e99e5b9a1385fe083a102; evidence
receipts/AF-PTE-015.json at 59b99b8af1cf99433257cdf9d2987d73f3698bb4.
Single 3B gate layer alignment 45088768 bytes; rank-eight BF16 factors
208896 bytes; 64 disjoint swap payload 544 bytes excluding manifest.
Alternative public Qwen3-0.6B config (revision
167b8104f88905a951069f5f95f9776908da5f68) 1024x3072 gate geometry,
two rows/page; 6291456 bytes per layer, rank-eight factors 65536 bytes.
Alternative not located locally or downloaded. Payload sizes are estimates,
not quality parity or peak training memory. Proposed first trial one gate
layer, sequence <=256, microbatch 1, <=32 optimizer steps per candidate
per seed, three seeds; measure peak memory, time, NLL and tool-call exact
match, and independently validate retention. No claim that these fit.
Observed 37756 KiB free swap, full I/O PSI 6.03%, 47160252 KiB available
RAM. Weight hash, config/license reconciliation, independent placement and
native build remain HOLD; no model load or full-weight scan performed.

## Next assignment — AF-PTE-016
Prepare a resumable bounded verification design for the published weight
identity, with final standard SHA256 of the entire file on a separately
admitted node. Chunk digests alone do not prove the published SHA256.
Obtain exact upstream config/tokenizer/license metadata and explain local
config changes without replacing originals. Determine existing trainer
integration for one-layer PTE/LoRA with fixed local evaluation budgets.
Keep native journal build and training on HOLD until independent placement
and provenance qualify; do not launch competing inference workloads.
