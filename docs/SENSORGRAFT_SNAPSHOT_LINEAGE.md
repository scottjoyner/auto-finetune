# SensorGraft CI snapshot lineage (PR #32–#46, Cargo v0.30.0)

This maps the 15 `/home/scott/ci/sensorgraft-pr*` snapshot directories to the
SensorGraft pull-request milestones they actually represent. It is a read-only
lineage note: no snapshot was changed, no PR was opened, and none of these
research artifacts authorize a production cutover.

## Version baseline inferred from README / PRODUCT / Cargo

All 15 snapshots declare the same package version:

    Cargo.toml:  version = "0.30.0"

`PRODUCT.md` (identical blob in every snapshot) states explicitly:

> The package currently identifies as Cargo v0.30.0, while
> research-product version tags describe independently reviewed milestones.

The newest numbered research-product tag in every snapshot `README.md` is
**M38 / v0.30.0 — local journal availability**. Therefore the 15 snapshots are
not 15 releases: they are successive *PR-level* milestones stacked on the same
v0.30.0 Cargo baseline, with no `Cargo.toml` version bump. The README does not
carry an `M##`/`v0.x.y` tag for any of them; the PR identity below comes from
matching snapshot file blobs to upstream commits whose subjects carry the
`(#NN)` PR suffix, cross-checked against GitHub PR titles and `validation.out`
test counts. The README/PRODUCT/Cargo text supplies the *milestone baseline*,
not a per-PR label.

Two README shapes occur:

- **Base M38 README** (blob `72b098b`): `sensorgraft-pr32-*` through
  `sensorgraft-pr43-metrics-recorder`.
- **README with the untagged "Opt-in local query-metrics capture for Trace
  Viewer" section plus the "Optional authenticated snapshot sidecar"
  subsection** (blob `2ac2fa2`): `sensorgraft-pr44-auth`,
  `sensorgraft-pr45-replay`, `sensorgraft-pr46-proof`.

The last three snapshots keep that same README blob; their later contracts are
visible in code (`src/query_metrics_export.rs`, `src/metrics_snapshot_auth.rs`,
`src/producer_proof.rs`) and sidecar artifacts, not in a new README version tag.
The `sensorgraft-pr46-proof` snapshot is the only one whose `Cargo.toml` /
`Cargo.lock` changed: it adds `ed25519-dalek = "2.2.0"` while keeping package
version `0.30.0`.

## Lineage table

Upstream repository: `/media/scott/data/git/sensorgraft`
(`https://github.com/scottjoyner/sensorgraft`). "Matched commit" is the commit
whose blob for the cited file is byte-identical to the snapshot copy.

| Snapshot dir | PR milestone (inferred) | Matched commit / decisive snapshot evidence | CI evidence |
| --- | --- | --- | --- |
| `sensorgraft-pr32-a4b17d25` | **PR #32** — Expand bounded read-only Cypher queries and typed aggregations (pre-merge local head) | `src/query.rs` matches `a4b17d2 fix(query): remove unsupported regex lookahead and satisfy Clippy`; `src/index.rs` is still the pre-zero-vector-tie state; GitHub PR head `4031ece2`, merge `ef11465b` | `validation.log` only (no `validation.out`) |
| `sensorgraft-pr32-merge-33f9366` | **PR #32** — same work, merged/integrated state | `src/index.rs` and `tests/indexed.rs` match `33f9366 fix(index): zero-vector cosine ties exact by node ID` (+ `962f6bf` test); adds four retrieval/planner/filter benchmark receipts | `PASS tests=233 targets=73` |
| `sensorgraft-pr33-fastpath` | **PR #33** — Restore safe indexed equality filtering for scored Cypher queries | `src/query.rs` matches `a9ee6e5 perf(query): restore safe indexed equality filtering for scored Cypher queries (#33)` (local twin `6dcc72a`) | `PASS tests=235 targets=74`, indexed-vs-reference speedup receipt |
| `sensorgraft-pr34-string-predicates` | **PR #34** — Cypher: bounded string predicates and multiline WHERE filters | `src/query.rs` matches `9ec8d2e feat(query): bounded Cypher string predicates and multiline WHERE (#34)` (local twin `89efb9e`) | `PASS tests=237 targets=74` |
| `sensorgraft-pr35-or` | **PR #35** — Cypher: bounded OR expressions with AND precedence | `src/query.rs` matches `e07d3d4 feat(query): bounded OR filters with AND precedence (#35)` (local twin `8d1575e`) | `PASS tests=240 targets=74` |
| `sensorgraft-pr36-next-chain` | **PR #36** — Cypher: exact two-edge NEXT patterns with named middle bindings | `src/query.rs` matches `836bb1a feat(query): exact two-edge NEXT pattern with named middle node (#36)` (local twin `bfbfd8e`) | `PASS tests=242 targets=74` |
| `sensorgraft-pr37-mixed-edges` | **PR #37** — Cypher: independently typed edges in bounded two-hop graph patterns | `src/query.rs` matches `76c5e99 feat(query): mixed relationship types in bounded two-edge chains (#37)` (local twin `171d52d`) | `PASS tests=244 targets=74` |
| `sensorgraft-pr38-three-edge` | **PR #38** — Cypher: three typed edges and four named graph bindings | `src/query.rs` matches `05fb8da feat(query): exact three typed edges with four named graph bindings (#38)` (local twin `4148321`) | `PASS tests=246 targets=74` |
| `sensorgraft-pr39-global-budget` | **PR #40** — Query: enforce query-wide edge expansion cap and avoid terminal frontier duplication (**directory label is off by one**) | `src/query.rs` matches `02e4188 perf(query): global traversal budget and lean final-hop frontier (#40)` (local twin `90c2389`); the one shared 100,000-edge cap | `PASS tests=248 targets=74` |
| `sensorgraft-pr41-pushdown` | **PR #41** — Query: safe bound-node predicate pushdown for bounded graph traversals | `src/query.rs` matches `709e292 perf(query): bound-node filter pushdown (#41)` (local twin `444a58d`); adds `xwing-validation.sh` | `PASS tests=251 targets=74` |
| `sensorgraft-pr42-metrics` | **PR #42** — Query: opt-in traversal metrics and measured filter-pushdown benchmark | `src/query.rs` matches `8f65dd8 feat(query): opt-in measured traversal reports and filter benchmark (#42)` (local twin `5734cac`); adds `bench-metrics.json` | `PASS tests=253 targets=75`, `MEASURED_METRICS_BENCH_PASS` |
| `sensorgraft-pr43-metrics-recorder` | **PR #43** — Metrics: opt-in local query execution capture for Trace Viewer | `src/query_metrics_export.rs` matches `5de4ea2 feat(metrics): opt-in local query event snapshot export (#43)` (local twin `ae468ab`); adds `end-to-end-smoke.py`, `live-metrics.jsonl` | `PASS tests=256 targets=76`; README still at base M38 blob |
| `sensorgraft-pr44-auth` | **PR #44** — Metrics: host-bound HMAC authentication for local snapshot export | `src/metrics_snapshot_auth.rs` matches `fd8908b feat(metrics): sign local snapshots with host-bound HMAC (#44)` (local twin `ae10d34`); adds `signed.jsonl.auth`, `test-auth.key`, `auth-validation.log`; README gains metrics + sidecar sections | `PASS tests=256 targets=76` |
| `sensorgraft-pr45-replay` | **PR #45** — Metrics: signed monotonic generations for replay-aware snapshots | `src/query_metrics_export.rs` matches `4a8237d feat(metrics): signed monotonic generation v2 snapshots (#45)` (local twin `3c91d88`); adds `replay-http-e2e.py`, `replay-validation.log`, `replay-target-validation.log` | `PASS tests=256 targets=76` |
| `sensorgraft-pr46-proof` | **PR #46** — Security: producer-only Ed25519 attestation of signed replay generations | `src/producer_proof.rs` matches `fb5d361 security(metrics): producer-only Ed25519 replay proof (#46)` (local twin `f1f13c2`); adds `proof-e2e.sh`, `proof-validation.log`, `full-validation.log`, `ed25519-dalek` dependency | `PASS tests=256 targets=76` |

## Lineage corrections and limits

- **There is no `sensorgraft-pr40` directory.** The directory labelled
  `sensorgraft-pr39-global-budget` is the global query expansion budget, which
  upstream is **PR #40**. The real PR #39 is an open audit item (bounded session
  registration / timestamp freshness) and is not represented by any snapshot.
- **Two PR #32 snapshots.** `pr32-a4b17d25` is the pre-merge local head used for
  validation; `pr32-merge-33f9366` is the integrated state after the exact
  zero-vector cosine tie fix landed. Both are the same PR milestone, not two
  releases.
- **`src/query.rs` stops changing after PR #42.** PRs #43–#46 are identified by
  `src/query_metrics_export.rs`, `src/metrics_snapshot_auth.rs`, and
  `src/producer_proof.rs` instead; test totals stay at 256 targets=76 across
  those four snapshots.
- **README lag.** The metrics-recorder snapshot (`pr43`) still has the base M38
  README even though upstream PR #43 added the section; the README section first
  appears in the `pr44` snapshot. Later snapshots inherit that README, so
  README alone cannot date PRs #45/#46.
- **Version interpretation.** `Cargo v0.30.0` is the package identifier
  throughout; `M38 / v0.30.0` is the last *tagged* research milestone in the
  README. The PR numbers above are GitHub review milestones, not semantic
  version bumps. All artifacts remain research-only with production and
  publication on HOLD as stated in `PRODUCT.md`.

## Method

1. Enumerated the 15 directories under `/home/scott/ci/sensorgraft-pr*`.
2. Read each `Cargo.toml`, `PRODUCT.md`, and the milestone/tag lines of
   `README.md` to establish the frozen v0.30.0 / M38 baseline.
3. Hashed distinctive snapshot files with `git hash-object` and located
   byte-identical blobs in the upstream sensorgraft Git history; commits with a
   `(#NN)` subject suffix give the PR number, and `gh pr list` confirmed the PR
   titles and merge commits.
4. Cross-checked each direction with `validation.out` test/target totals and
   the presence of PR-specific scripts, logs and sidecar files.
