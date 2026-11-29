# SensorGraft MCP source recovery note

November 28, 2026 — RECOVERY PLANNING ONLY. No source has been restored, no
remote host has been trusted, and no MCP service has been deployed.

## Findings

- There is **no local SensorGraft git repository or worktree**: `/home/scott/git`
  contains no `sensorgraft*` directory. The only SensorGraft source available
  on this machine is the set of exported, committed-state snapshot trees under
  `/home/scott/ci/sensorgraft-*`. These are plain trees (no `.git` metadata);
  upstream commit identities cannot be recovered from them alone.
- Snapshot chain (all with `Cargo.toml`, `Cargo.lock`, `src/`, `docs/`,
  `tests/`, and validation logs): `pr32-a4b17d25`, `pr32-merge-33f9366`,
  `pr33-fastpath`, `pr34-string-predicates`, `pr35-or`, `pr36-next-chain`,
  `pr37-mixed-edges`, `pr38-three-edge`, `pr39-global-budget`,
  `pr41-pushdown`, `pr42-metrics`, `pr43-metrics-recorder`, `pr44-auth`,
  `pr45-replay`, `pr46-proof`.
- Latest local snapshot is `/home/scott/ci/sensorgraft-pr46-proof` (files dated
  2026-10-31). Its `validation.out` records `PASS tests=256 targets=76` and
  `PASS fmt + clippy + four receipts + four smoke benchmarks`; `ci-validate.sh`
  is the repeatable offline gate.
- The snapshots **predate the November MCP coordination work**. No local
  snapshot contains `src/bin/sg_mcp_coordination.rs` or the
  `MCP_COORDINATION_*` / `MCP_LIVE_VS_PRIMITIVE_CONTRACT_GAP_20261128` docs.
  Those files were observed only in `/home/scott/git/sensorgraft` on x1-370
  (commits `38b7b40b` "feat(mcp): bounded JSON-RPC stdio transport for
  coordination primitives", `3bb3bcd8` "docs(coord): record live MCP vs Rust
  primitive contract gap", HEAD `3f15db4c` on 2026-11-28).

## x1-370 status: dead as a source/custody path

- x1-370's shared `SSD_4TB` export is gone: `findmnt -T /media/scott/SSD_4TB`
  on that host resolves to `/`, and the local mount
  `/media/scott/SSD_4TB` returns `Input/output error` (EIO).
- The host had repeated Samsung 990 PRO controller departures and an ext4
  emergency read-only shutdown on 2026-11-23; recovery required full power
  removal and WoL. SSH may answer after a reboot, but that does **not**
  re-establish it as a reliable or authorized source of truth.
- Recovery planning must not depend on fetching anything from x1-370. Remote
  ingest already treats it as a dead host and backs off on SSH transport
  failure (see the `remote_unreachable` classifier in the auto-ingest
  supervisor, commit `98b96fa`).

## Next steps

1. **Freeze evidence.** Treat `/home/scott/ci/sensorgraft-*` as read-only;
   record a SHA-256 manifest of the latest snapshot (`Cargo.lock`, `src/`,
   `docs/`, `tests/`, `validation.out`) before any copy is made. Do not edit
   snapshots in place.
2. **Re-anchor locally.** Copy `sensorgraft-pr46-proof` into a new local git
   worktree, create an initial commit, and record in the commit message that
   it is derived from an exported snapshot with unknown upstream hashes. Keep
   the snapshot chain unchanged as lineage evidence.
3. **Re-validate offline** before any use:
   `cargo fmt --all -- --check`,
   `cargo test --offline --locked --all-targets -- --test-threads=1`,
   `cargo clippy --offline --locked --lib -- -D warnings`, then the four receipt
   checks and smoke benchmarks from `ci-validate.sh`. Note that single-threaded
   test execution was needed historically for parallel-load flakiness.
4. **Scope the MCP gap explicitly.** Decide whether recovery needs the November
   `sg_mcp_coordination.rs` / M2 coordination work. If so, that is a separate,
   operator-approved one-time rescue from the x1-370 repo commits named above:
   copy as *untrusted* source into the new local worktree, diff against
   `pr46-proof`, review, re-validate, and pin hashes in this document. Never
   make an ongoing pipeline depend on x1-370.
5. **Honor repository boundaries.** Per `PRODUCT.md` in the snapshots,
   auto-finetune owns only LFM3 inference adapters, offline dataset review,
   LoRA training/evaluation and candidate promotion — never the graph store.
   Treat trace-memory envelopes as untrusted metadata-only observations; tensor
   overlays are activations, not learned weights. Keep keys, raw traces,
   SQLite/JSONL private data and model files out of Git.
6. **Close the loop.** Update this note with the new repo path, head commit,
   snapshot manifest hash and validation results once steps 2–4 are complete;
   until then, cite this file as the hold record for any SensorGraft MCP work.
