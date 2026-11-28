# Standalone Agnes benchmark harness — provenance and status (2026-11-28)

This note records the exact entry points and evidence status of
`benchmark/harness.py`, a **standalone** before/after generation benchmark that
is easy to confuse with the agentic benchmark documented in `README.md`. No
production code was changed and the harness was **not run** to produce this
note.

## Why this matters

`README.md` → "The Agentic Benchmark (`src/bench.py`)" describes task-completion
runs driven through `python -m src.cli bench` / `bench-matrix`, with concrete
checkers (`file_exists`, `command_exit`, …). `benchmark/harness.py` is a
**different** thing: a single-model token-throughput / keyword-coherence probe
with no CLI subcommand wired to it (no `bench-harness` entry in `src/cli.py`).
Citing one as evidence of the other is a category error, and an absent result
file is not a zero, a regression, or a pass.

## Exact entry points (as committed — not executed here)

| Item | Value |
|------|-------|
| Script | `benchmark/harness.py` (`python benchmark/harness.py` from the repo root) |
| package | none: it does `sys.path.insert(0, '/home/scott/git/auto-finetune/src')` — an **external** checkout, not this worktree |
| Model | `/home/scott/.cache/lm-studio/models/Agnes-AI/Agnes-3.0-Flash` (hardcoded local LM Studio path) |
| Functions | `load_model()`, `benchmark_gen(tokenizer, model, prompt, max_new_tokens=100)`, `coherence_score(response)`, `main()` |
| Output | `benchmark/results.json` — written to the hardcoded absolute path `/home/scott/git/auto-finetune/benchmark/results.json`, i.e. **outside this worktree** |
| Result keys | `load_time`, `gen_time`, `tok_s`, `coherence`, `full_gen_time`, `full_tok_s` |
| Distinct CLI benchmark | `python -m src.cli bench --runner=... --model=...` and `bench-matrix` (`src/bench.py`) — task suites, not this harness |

`benchmark_gen` tokenizes with `max_length=262144`, generates on `cuda:0`, and
derives `tok_s = max_new_tokens / gen_time`; `coherence_score` is the fraction
of six literal keywords (`action`, `risk`, `summary`, `flag`, `anomaly`,
`resource`) appearing in the response. These are proxy metrics, not task
completion.

## Provenance

- Survey base: commit `ed7f912` (`agent/repo-slice-auto-finetune-20261128`).
- `benchmark/harness.py` was added in `971b3cd` ("Add KV-cache system,
  evaluation engine, prompt/filter prep, benchmark harness"); `git log --oneline
  -- benchmark/harness.py` shows that as its only commit.
- Evidence used: read-only inspection of `README.md`, `benchmark/harness.py`,
  `src/cli.py`, the git log, and `git ls-files benchmark`. No model load, GPU,
  network, download, training, or benchmark execution occurred.
- `logs/sglang-server.log` contains entries dated 2026-09-13 for an sglang
  server serving the same Agnes model path (with Mistral regex tokenizer
  warnings). That is an inference-server session, **not** a harness run and not
  a source of any metric above.

## NO_DATA (unrun results)

- **NO_DATA** — no `benchmark/results.json` is tracked (`git ls-files benchmark`
  lists only `harness.py`); no result file is present in the worktree.
- `load_time`, `gen_time`, `tok_s`, `coherence`, `full_gen_time`, `full_tok_s`:
  **NO_DATA** for this worktree and commit. Do not interpret the missing file as
  a failed run, a zero score, or evidence about any finetune.
- No before/after comparison exists in the repository. A future run would
  require a GPU, the local model path, and a destination outside this worktree;
  record its date, commit, model revision, and the full `results.json` before
  quoting any number as measured.
