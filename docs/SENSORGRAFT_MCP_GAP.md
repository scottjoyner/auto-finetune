# SensorGraft MCP coordination gap: dead x1-370 source, recoverable trees, rebuild plan

November 28, 2026 — **RECOVERY PLANNING ONLY.** No MCP service was enabled, no
config was flipped, no remote host was trusted, and no code was restored from
x1-370. This document records the source-level gap left by the dead host, what
local evidence can still anchor a rebuild, and the order of operations for a
future operator-approved rebuild.

Companion hold record: `docs/SENSORGRAFT_MCP_RECOVERY.md` on
`parallel-slice-1` (commit `00e1145`). That note checked `/home/scott/git` and
concluded there was no local SensorGraft git repo. This note updates that
finding: an **independent clone from GitHub** exists at
`/media/scott/data/git/sensorgraft` (see "Recoverable sources" below), so the
November MCP work is recoverable without touching x1-370.

## 1. What MCP coordination source lived on x1-370

Local evidence identifies two commits on the x1-370 SensorGraft repo. Both are
verified in the independent local clone with full hashes:

| Commit | Full hash | Date | Content |
|---|---|---|---|
| `38b7b40b` | `38b7b40bf924a543951a3b004ec78acac655a485` | 2026-11-26 | `feat(mcp): bounded JSON-RPC stdio transport for coordination primitives` — adds `src/bin/sg_mcp_coordination.rs` (973 lines, one file) |
| `3bb3bcd8` | `3bb3bcd8b556b34a4b6f65a1fb0e83d24decd6b6` | 2026-11-28 | `docs(coord): record live MCP vs Rust primitive contract gap` — adds `docs/MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128.md` (94 lines, one file) |

The x1-370 tree was reported at HEAD `3f15db4c` on 2026-11-28
(`test(coord): pin LIVE sg_capacity_breakdown with hermetic offline cases`).

### 1.1 The Rust transport (`38b7b40b`)

`src/bin/sg_mcp_coordination.rs` is a hand-rolled, newline-delimited JSON-RPC
2.0 stdio server (no MCP SDK and no new crates; uses the already-vendored
`serde_json` and `sha2`). It wraps — and does not widen —
`sensorgraft::coordination::{Coordinator, Lease}`, the cooperative
session/lease registry introduced earlier by commit `20cd831`
(`feat(coordination): cooperative session/lease registry with fencing tokens`,
2026-11-26; `src/coordination.rs` is **absent** from the October snapshots).

Load-bearing properties of the transport:

- Bounds: `MAX_LINE = 64 KiB`, `MAX_ACTIVE = 16`, `MAX_QUEUED = 64` (design
  targets, not measured runtime guarantees), TTL `1_000..300_000` ms,
  `MAX_STATE_BYTES = 1 MiB`, 32-hex-char opaque session IDs (`s_<hex>`).
- Seven implemented tools: `session_register`, `lease_acquire`,
  `lease_renew`, `lease_release`, `validate`, `list_sessions`, `queue_depth`.
  The design doc `docs/MCP_REALTIME_COORDINATION_DESIGN_20261126.md` specifies
  an eleven-tool surface (adds `claim`, `ack`, `append_event`, `read_head`,
  `session_evict`); those were never implemented in this binary. Do not quote
  the design surface as shipped.
- Privacy boundary: only opaque pseudonyms, fencing tokens and expiries are
  returned; `label_hmac`, `client_nonce`, tool arguments and the JSON-RPC `id`
  never enter tool results, the registry or logs (the protocol envelope must
  echo `id` for framing). Errors carry fixed codes, not untrusted messages.
- Inline unit tests live in the same file (`#[cfg(test)]` at line 631; tests at
  lines 694, 744, 807, 880, 909, 944).

### 1.2 The contract gap doc (`3bb3bcd8`)

`docs/MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128.md` is a research/handoff
document, not enablement. It compares the Rust primitive/design contract with
the **live private Python MCP server pair** actually called by OpenCode agents
on x1-370 (`sensorgraph-coord` / `sensorgraph-coord-rw` in `opencode.json`).
Key divergences it records:

| Concern | Rust primitive / design | Live MCP (`server-rw.py`) |
|---|---|---|
| Admission | `MAX_ACTIVE=16` enforced in `sg_mcp_coordination.rs`; `MAX_QUEUED=64` is description-only (primitive is fail-fast, `queue_depth` always 0) | No active cap in `sg_register_agent`; census grew 219 → 223 agents |
| Lease TTL | 1 s–5 min in the wrapper; positive-duration checks in the primitive | `1 <= ttl_sec <= 3600` (1 h) |
| Fence on renew | Monotonic `u64` token assigned at acquire and **unchanged** by renew | `epoch` **increments** on renew; release requires token + epoch |
| Identity | Opaque `s_<32hex>` server-issued pseudonym | Caller-supplied arbitrary string ≤200 chars; no authenticated sessions |
| Liveness | Explicit renew; TTL miss evicts | Heartbeat sets `active`; no reaper / `session_evict` |
| Observability | `list_sessions`, `queue_depth` | Agent list + observations only; no lease/status view |
| Reviewer default | Design says read-only surface | `sensorgraph-coord` is `enabled:false`; only the RW surface is live |

Live probe evidence in that doc: a fencing round-trip on a unique test resource
(`lease_acquire` → epoch 1, `lease_renew` → epoch 2, release with epoch 1 →
`stale_fencing_token`, release with epoch 2 → success; no lease retained), six
concurrent sessions on the same instance (concurrent *use*, **not** a capacity
measurement), and observations `o_66055963107ac4f55d046c7fdb87ab7d` /
`o_b843520db978c89be745c656840d3751`. Real K-session capacity is **UNVERIFIED**
(§4.5 sweep and ≥24 h soak not run; branch
`agent/mcp-capacity-soak-r43-20261127` carries a `NO DATA` guard). Remediation
branches r39–r46 already exist unmerged; the bottleneck is integration, not new
code. All probes ran under launch guard `HOLD`, with scratch on the 4TB SSD.

## 2. Why x1-370 is a dead custody path

- On 2026-11-23 06:00 EST the Samsung 990 PRO (`nvme1n1p1`) had an EIO storm;
  ext4 went `emergency_ro` + shutdown, taking Docker/git-router-1 down. This
  was the **third controller departure in 8 days** (local evidence: opencode
  log lines 161238, 161263, 161283).
- Warm reboots did not re-enumerate the drive. It returned only after a **full
  power removal plus Wake-on-LAN**; a reboot answering SSH does not make the
  host a reliable source of truth.
- Locally, `/media/scott/SSD_4TB` still returns `Input/output error` (EIO), and
  `findmnt -T /media/scott/SSD_4TB` on that host resolves to `/` — the shared
  export the old tree lived on is gone.
- Auto-ingest already treats the host as dead: commit `98b96fa` classifies SSH
  transport failures as `remote_unreachable` and stops dispatching remaining
  remote days rather than retrying in a tight loop.

**Rule:** do not fetch, rsync, or wait on x1-370 for this rebuild.

## 3. What is recoverable locally

### 3.1 Snapshot trees — engine baseline only

`/home/scott/ci/sensorgraft-*` contains a chain of plain exported trees (no
`.git`, upstream commit identities not recoverable from the trees alone):

`pr32-a4b17d25`, `pr32-merge-33f9366`, `pr33-fastpath`,
`pr34-string-predicates`, `pr35-or`, `pr36-next-chain`, `pr37-mixed-edges`,
`pr38-three-edge`, `pr39-global-budget`, `pr41-pushdown`, `pr42-metrics`,
`pr43-metrics-recorder`, `pr44-auth`, `pr45-replay`, `pr46-proof`.

Latest is `/home/scott/ci/sensorgraft-pr46-proof` (files dated 2026-10-31). Its
`validation.out` reads `PASS tests=256 targets=76` and
`PASS fmt + clippy + four receipts + four smoke benchmarks`; `ci-validate.sh`
is the repeatable offline gate (single-threaded tests were historically
required for parallel-load flakiness).

Recoverable from the snapshots:

- `Cargo.toml`, `Cargo.lock`, `PRODUCT.md`, `src/`, `docs/` (72 files),
  `tests/` (32 files), `research/`, validation logs and receipts.
- The Oct-27 precursor `docs/FLEET_COMMANDER_NATIVE_MCP_AUDIT_BRIDGE_20261027.md`
  and `research/results/native_mcp_audit_metadata_bridge_20261027.json`.

Not recoverable from any snapshot:

- `src/coordination.rs` (`20cd831`), `src/bin/sg_mcp_coordination.rs`
  (`38b7b40b`), `docs/MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128.md`
  (`3bb3bcd8`), `docs/MCP_REALTIME_COORDINATION_DESIGN_20261126.md`,
  the `MCP_COORDINATION_*` tests, `tools/check_mcp_coordination_contract_r30.py`,
  or any of the r39–r46 hardening work. All of that is November work,
  postdating `pr46-proof`.

So the snapshots anchor the **pre-MCP engine baseline** and its passing gate;
they do **not** contain the missing MCP coordination source.

### 3.2 Independent local clone — the actual MCP recovery anchor

`/media/scott/data/git/sensorgraft` is a clean `main` clone tracking
`origin/main` from `https://github.com/scottjoyner/sensorgraft.git` (reflog:
`clone: from https://github.com/scottjoyner/sensorgraft.git`, 2026-11-28).
Its history contains `20cd831`, `38b7b40b`, `3bb3bcd8`, `3f15db4c` and later
integration commits (local `main` HEAD was `4e65a34` at review time). It also
contains the design doc, the report-only contract checker
`tools/check_mcp_coordination_contract_r30.py` plus its test, the `COORD_*`
docs, `scripts/coord_writer_r27.py`, and the `tools/coord_*` harnesses.

This is a **custody path independent of x1-370**. Treat it as untrusted source
until pinned and re-validated; do not edit its working tree in place (use a
fresh worktree), do not force-push/reset/clean, and do not overwrite another
session's uncommitted files there.

### 3.3 Other local evidence pointers

- Hold note: `docs/SENSORGRAFT_MCP_RECOVERY.md`, commit `00e1145`
  (`parallel-slice-1`).
- Read-only manifest tooling: `scripts/sensorgraft_snapshot_hash.py` (commit
  `8c82a68`, `parallel-slice-11`) and `scripts/sensorgraft_snapshot_diff.py`
  plus `tests/test_sensorgraft_snapshot_diff.py` (commit `d2cc9b5`,
  `parallel-slice-12`). These are on other branches; cherry-pick or run from
  those branches rather than assuming they exist here.
- x1-370 hardware failure narrative and timestamps: opencode log lines
  161238–161284 (2026-11-23 P0/P1 alerts), 188156–188261 (final I/O probes),
  192578 (`98b96fa` ingest-backoff commit).

## 4. Concrete rebuild steps (future, operator-approved)

0. **Keep the guard.** `fleet-launch-pressure-guard-v1.py` must return PASS and
   an operator must approve a one-time rescue before any source is promoted.
   This document is not authorization to enable MCP.

1. **Freeze the snapshots read-only.** Do not edit `/home/scott/ci/sensorgraft-*`
   in place. Generate a deterministic SHA-256 inventory of `pr46-proof` (and
   the chain) with the slice-11 tool, then record the manifest hash here:

   ```sh
   python3 scripts/sensorgraft_snapshot_hash.py \
     --root /home/scott/ci --snapshot sensorgraft-pr46-proof \
     --out /tmp/opencode/sensorgraft-pr46-proof.sha256.json
   sha256sum /tmp/opencode/sensorgraft-pr46-proof.sha256.json
   ```

   A partial (`complete: false`) manifest is not an integrity receipt.

2. **Pin the recovery commits from the independent clone.** No x1-370 I/O:

   ```sh
   git -C /media/scott/data/git/sensorgraft rev-parse \
     38b7b40bf924a543951a3b004ec78acac655a485 \
     3bb3bcd8b556b34a4b6f65a1fb0e83d24decd6b6
   git -C /media/scott/data/git/sensorgraft cat-file -t <hash>
   ```

3. **Create a fresh worktree; import the three source artifacts.** Start from
   a reviewed commit on `main` that already contains both commits (verify the
   hash at execution time), not from a snapshot:

   ```sh
   git -C /media/scott/data/git/sensorgraft worktree add \
     /media/scott/data/worktrees/sensorgraft-mcp-rebuild-20261128 <reviewed-head>
   cd /media/scott/data/worktrees/sensorgraft-mcp-rebuild-20261128
   git show 38b7b40b:src/bin/sg_mcp_coordination.rs > /tmp/opencode/sg_mcp_coordination.rs
   git show 3bb3bcd8:docs/MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128.md \
     > /tmp/opencode/MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128.md
   sha256sum /tmp/opencode/sg_mcp_coordination.rs \
     /tmp/opencode/MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128.md
   ```

   Diff the imported tree against the `pr46-proof` baseline to make the delta
   explicit (`scripts/sensorgraft_snapshot_diff.py` from slice-12, or
   `diff -qr`, excluding `target/`). Record the resulting hashes in section 6.

4. **Re-validate offline before any use** (snapshot gate, then MCP gate):

   ```sh
   cd /home/scott/ci/sensorgraft-pr46-proof && bash ci-validate.sh
   cd /media/scott/data/worktrees/sensorgraft-mcp-rebuild-20261128
   cargo fmt --all -- --check
   cargo test --offline --locked --all-targets -- --test-threads=1
   cargo clippy --offline --locked --lib -- -D warnings
   cargo build --offline --locked --bin sg_mcp_coordination
   python3 tools/test_check_mcp_coordination_contract_r30.py
   python3 tools/check_mcp_coordination_contract_r30.py --repo .   # report-only
   ```

   The contract checker is a static source-anchor pin, not a runtime test;
   exit 1 means a claimed guard is unanchored (fail closed), exit 2 is
   usage/IO. Never treat its PASS as measured capacity or authorization.

5. **Scope the live-vs-primitive gap explicitly.** The Python live path
   (`server-rw.py`, `opencode.json`) lived on x1-370 and is **not** in the
   snapshots or the Rust binary. If the live path is needed, it must be
   rewritten/reviewed separately with tests for: bounded admission with stale
   reconciliation, unified fence semantics (token vs epoch), identity, TTL
   bounds, a reaper/read-only reviewer surface, and observability. Integrate
   the existing r39–r46 branches in the order given in the gap doc
   (r39+r40 → r41/r42 → r43–r46), each in a unique worktree. Do not merge or
   deploy while the guard is HOLD. No concurrency number may be quoted until
   the §4.5 sweep and ≥24 h soak have actually run.

6. **Honor repository boundaries.** Per `PRODUCT.md` in the snapshots,
   auto-finetune owns only LFM3 inference adapters, offline dataset review,
   LoRA training/evaluation and candidate promotion — **never the graph
   store**. Treat trace-memory envelopes as untrusted metadata-only
   observations; tensor overlays are activations, not learned LoRA weights.
   Keep keys, raw traces, SQLite/JSONL private data and model files out of Git.

7. **Close the loop.** Update section 6 with the worktree path, reviewed head
   commit, manifest hash, per-file hashes and validation results. Until steps
   1–6 are complete, cite this file and `SENSORGRAFT_MCP_RECOVERY.md` as the
   hold record for any SensorGraft MCP work.

## 5. Explicitly not claimed

- No MCP service is running, deployed, enabled or configured as a result of
  this document; no config flip, service restart, DB mutation or CI change.
- No measured multi-session capacity, no authenticated/multi-tenant result.
- No claim that the x1-370 repo or its SSD export is still readable.
- No claim that the GitHub mirror is authoritative; it is an untrusted-but-
  independently-available source that must be reviewed and re-validated.
- No recovery of the live Python server pair from any local snapshot.

## 6. Close-out record (fill when rebuilt)

- Snapshot manifest SHA-256: _pending_
- Reviewed head commit used: _pending_
- `sg_mcp_coordination.rs` SHA-256: _pending_
- `MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128.md` SHA-256: _pending_
- Offline validation results (snapshot + MCP gates): _pending_
- Operator approval / guard status: _pending_
