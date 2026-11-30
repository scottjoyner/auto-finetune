"""Hermetic tests for src.cli helpers and _dispatch (main() is out of scope).

Every handler reached here is a stub injected into ``sys.modules``; no model is
loaded, no GPU or network is used, and all files live under pytest's tmp_path.
The tests pin argument wiring that the real handlers depend on but that cannot
be exercised offline.
"""
from __future__ import annotations

import contextlib
import json
import sys
import types
from types import SimpleNamespace

import pytest

import src.cli as cli
from src.config import Config


@contextlib.contextmanager
def stub_modules(**modules):
    """Temporarily replace lazy-imported handler modules with pure stubs."""
    originals = {}
    for name, attrs in modules.items():
        fake = types.ModuleType(name)
        pairs = attrs.items() if isinstance(attrs, dict) else vars(attrs).items()
        for key, value in pairs:
            setattr(fake, key, value)
        originals[name] = sys.modules.get(name)
        sys.modules[name] = fake
    try:
        yield
    finally:
        for name, original in originals.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@pytest.fixture
def cfg(tmp_path):
    """A Config rooted entirely in tmp_path (no default/operator paths)."""
    return Config(raw={
        "paths": {
            "cleaned_dir": str(tmp_path / "cleaned"),
            "dataset_dir": str(tmp_path / "datasets"),
            "analysis_dir": str(tmp_path / "analysis"),
            "lock_dir": str(tmp_path / "locks"),
        },
        "train": {"model_name": "fake/model"},
    })


# --------------------------------------------------------------------------- #
# argument parsers
# --------------------------------------------------------------------------- #
def test_parse_source_and_label_pick_first_exact_match():
    assert cli._parse_source(["x", "--source=hermes", "--source=opencode"]) == "hermes"
    assert cli._parse_source(["x", "--source="]) == ""
    assert cli._parse_source(["x", "--source", "--sourcex=bad"]) is None
    assert cli._parse_label(["x", "--label=", "--label=ssd"]) == ""
    assert cli._parse_label(["x", "--labels=bad"]) is None


def test_parse_str_flag_preserves_empty_and_embedded_equals():
    assert cli._parse_str_flag(["--out=", "--out=/x"], "--out") == ""
    assert cli._parse_str_flag(["--path=a=b"], "--path") == "a=b"
    assert cli._parse_str_flag(["--pathx=no"], "--path") is None
    assert cli._parse_str_flag(["--path"], "--path") is None
    # The name is used verbatim: bare and dashed spellings are different keys.
    assert cli._parse_str_flag(["path=bare"], "path") == "bare"
    assert cli._parse_str_flag(["path=bare"], "--path") is None


def test_parse_int_flag_first_match_and_invalid_short_circuits():
    assert cli._parse_int_flag(["--cap=-3", "--cap=9"], "--cap") == -3
    assert cli._parse_int_flag(["--cap= 7 ", "--cap=9"], "--cap") == 7
    assert cli._parse_int_flag(["--cap=0", "--cap=9"], "--cap") == 0
    # The parser returns None on the first malformed value rather than
    # continuing to a later valid one.
    assert cli._parse_int_flag(["--cap=abc", "--cap=9"], "--cap") is None
    assert cli._parse_int_flag(["--cap=1.5"], "--cap") is None
    assert cli._parse_int_flag(["--cap="], "--cap") is None
    assert cli._parse_int_flag(["--capx=4"], "--cap") is None


def test_parse_str_flags_keeps_every_match_in_order():
    argv = ["--dataset=a", "--dataset=", "--datasetx=no", "--dataset=b=c"]
    assert cli._parse_str_flags(argv, "--dataset") == ["a", "", "b=c"]
    assert cli._parse_str_flags([], "--dataset") == []


def test_has_flag_matches_exact_tokens_only():
    argv = ["--dry-run", "--dry-runx", "--dry-run=1"]
    assert cli._has_flag(argv, "--dry-run") is True
    assert cli._has_flag(argv, "--dry-runx") is True
    assert cli._has_flag(["--dry-runx"], "--dry-run") is False
    assert cli._has_flag(["--dry-run=1", "--other"], "--dry-run") is False
    assert cli._has_flag([], "--dry-run") is False


# --------------------------------------------------------------------------- #
# spec builders (host state fully overridden)
# --------------------------------------------------------------------------- #
def test_lmstudio_specs_missing_root_is_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("LMSTUDIO_MODELS_DIR", str(tmp_path / "absent"))
    assert cli._lmstudio_specs() == []


def test_lmstudio_specs_reads_nested_gguf_tree(monkeypatch, tmp_path):
    root = tmp_path / "models"
    (root / "z-model" / "sub").mkdir(parents=True)
    (root / "a-model").mkdir()
    (root / "z-model" / "sub" / "weights.gguf").write_bytes(b"")
    (root / "a-model" / "weights.gguf").write_bytes(b"")
    (root / "notes.txt").write_text("not a model")
    monkeypatch.setenv("LMSTUDIO_MODELS_DIR", str(root))
    monkeypatch.setenv("LMSTUDIO_URL", "http://example.test/v1")
    monkeypatch.setenv("LMSTUDIO_API_KEY", "test-key")
    specs = cli._lmstudio_specs()
    # Model id is the file's immediate parent folder (rglob is recursive), so
    # a nested gguf is named for its subfolder, not the top-level model dir.
    assert [s["name"] for s in specs] == ["a-model", "sub"]
    assert specs[0] == {
        "name": "a-model", "runner": "api", "base_url": "http://example.test/v1",
        "model": "a-model", "api_key": "test-key",
    }
    assert specs[1]["model"] == "sub"


def test_local_ref_specs_env_override_and_merged_adapters(monkeypatch):
    monkeypatch.setenv("LOCAL_REF_MODEL", "/fake/qwen2.5-7b")
    monkeypatch.setattr(
        cli.os.path, "exists",
        lambda p: p == "/media/scott/data/finetune-staging/outputs/checkpoints/"
                   "toolcall-v5-3b-ssd-merged/config.json",
    )
    specs = cli._local_ref_specs()
    assert specs[0] == {
        "name": "qwen2.5-7b", "runner": "local-chat",
        "model_path": "/fake/qwen2.5-7b",
    }
    assert specs[1] == {
        "name": "ft-ssd", "runner": "subagent",
        "model_path": "/media/scott/data/finetune-staging/outputs/checkpoints/"
                      "toolcall-v5-3b-ssd-merged",
        "variant": "auto",
    }


# --------------------------------------------------------------------------- #
# _dispatch: holdout / report wiring (handlers stubbed)
# --------------------------------------------------------------------------- #
def test_format_applies_benchmark_holdout_by_default(cfg, capsys):
    calls = []
    with stub_modules(**{
        "src.format_dataset": types.SimpleNamespace(
            main=lambda *a, **k: calls.append((a, k)) or 2,
            verify_holdout=lambda d, e: {"status": "clean", "n_rows": 1, "n_sessions": 1},
        ),
        "src.analyze": types.SimpleNamespace(
            benchmark_session_ids=lambda path: {"bench-1"}),
    }):
        rc = cli._dispatch(["cli", "format", "--label=x"], cfg=cfg)
    assert rc == 0
    assert calls == [((cfg,), {"source": None, "label": "x", "exclude": {"bench-1"}})]
    assert "holdout verify: clean" in capsys.readouterr().out


def test_format_no_holdout_opt_out_skips_exclusion(cfg):
    calls = []

    def forbidden(path):
        raise AssertionError("benchmark_session_ids must not be called")

    with stub_modules(**{
        "src.format_dataset": types.SimpleNamespace(
            main=lambda *a, **k: calls.append(k) or 1,
            verify_holdout=lambda *a, **k: pytest.fail("no exclusion to verify"),
        ),
        "src.analyze": types.SimpleNamespace(benchmark_session_ids=forbidden),
    }):
        rc = cli._dispatch(
            ["cli", "format", "--no-holdout=1", "--holdout=ignored"], cfg=cfg)
    assert rc == 0
    assert calls == [{"source": None, "label": None, "exclude": set()}]


def test_format_all_split_runs_three_sources(cfg, capsys):
    calls = []
    with stub_modules(**{
        "src.format_dataset": types.SimpleNamespace(
            main=lambda *a, **k: calls.append(k["source"]) or 2,
            verify_holdout=lambda *a, **k: {"status": "clean"},
        ),
        "src.analyze": types.SimpleNamespace(benchmark_session_ids=lambda p: set()),
    }):
        rc = cli._dispatch(["cli", "format", "--all-split"], cfg=cfg)
    assert rc == 0
    assert calls == ["hermes", "opencode", None]
    assert "[format] wrote 6 examples" in capsys.readouterr().out


def test_format_contaminated_holdout_returns_3(cfg, capsys):
    with stub_modules(**{
        "src.format_dataset": types.SimpleNamespace(
            main=lambda *a, **k: 1,
            verify_holdout=lambda *a, **k: {
                "status": "contaminated", "n_rows": 2, "n_sessions": 2,
                "leaked": ["leaked-session"],
            },
        ),
        "src.analyze": types.SimpleNamespace(
            benchmark_session_ids=lambda p: {"leaked-session"}),
    }):
        rc = cli._dispatch(["cli", "format", "--label=x"], cfg=cfg)
    out = capsys.readouterr().out
    assert rc == 3
    assert "LEAK leaked-session" in out


def test_combine_unverifiable_holdout_returns_3(cfg, capsys):
    with stub_modules(**{
        "src.analyze": types.SimpleNamespace(
            benchmark_session_ids=lambda p: {"bench-1"}),
        "src.format_dataset": types.SimpleNamespace(
            combine=lambda *a, **k: None,
            verify_dataset=lambda *a, **k: {
                "status": "unverifiable", "n_rows": 0, "n_sessions": 0, "leaked": [],
            },
        ),
    }):
        rc = cli._dispatch(["cli", "combine", "--holdout=/fake"], cfg=cfg)
    assert rc == 3
    assert "no provenance" in capsys.readouterr().out


def test_strata_forwards_bucket_map_balance_cap_and_holdout(cfg, tmp_path, capsys):
    bm = tmp_path / "buckets.json"
    bm.write_text('{"coding": 4}')
    out_dir = tmp_path / "strata"
    seen = {}

    def emit(cfg_arg, bucket_map, out, **kwargs):
        seen.update(bucket_map=bucket_map, out=out, **kwargs)
        return {"coding": 3, "excluded": 1}

    with stub_modules(**{
        "src.format_dataset": types.SimpleNamespace(
            emit_strata=emit,
            verify_holdout=lambda *a, **k: {"status": "clean", "n_rows": 1, "n_sessions": 1},
        ),
        "src.analyze": types.SimpleNamespace(benchmark_session_ids=lambda p: {"bench-1"}),
    }):
        rc = cli._dispatch([
            "cli", "strata", f"--bucket-map={bm}", f"--out={out_dir}",
            "--balance", "--cap=7", "--holdout=/fake",
        ], cfg=cfg)
    assert rc == 0
    assert seen == {
        "bucket_map": {"coding": 4}, "out": str(out_dir),
        "balance": True, "cap": 7, "exclude": {"bench-1"},
    }
    assert "held out 1 benchmark sessions" in capsys.readouterr().out


def test_verify_writes_jsonl_report(cfg, tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"id": 1}\n')
    out = tmp_path / "reports" / "verify.jsonl"
    summary = {"n_tasks": 1, "sessions_found": 1, "checks_passed": 1,
               "pass_rate": 1.0, "unsupported_checks": 0}
    with stub_modules(**{
        "src.verify": types.SimpleNamespace(
            verify_all=lambda t, c: [{"id": 1, "ok": True}],
            summarize=lambda results: summary,
        ),
    }):
        rc = cli._dispatch(["cli", "verify", f"--tasks={tasks}", f"--out={out}"], cfg=cfg)
    assert rc == 0
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {"id": 1, "ok": True}]
    assert "pass_rate=1.0" in capsys.readouterr().out


def test_verify_missing_tasks_returns_2(cfg, tmp_path, capsys):
    tasks = tmp_path / "missing.jsonl"
    rc = cli._dispatch(["cli", "verify", f"--tasks={tasks}"], cfg=cfg)
    assert rc == 2
    assert "tasks not found" in capsys.readouterr().out


def test_verify_exec_forwards_timeout(cfg, tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("{}")
    seen = {}
    summary = {"n_tasks": 0, "sessions_found": 0, "checks_passed": 0,
               "pass_rate": 0.0, "unsupported_checks": 0}

    def fake_exec(t, c, timeout):
        seen["timeout"] = timeout
        return []

    with stub_modules(**{
        "src.verify": types.SimpleNamespace(summarize=lambda results: summary),
        "src.verify_exec": types.SimpleNamespace(verify_all_exec=fake_exec),
    }):
        rc = cli._dispatch([
            "cli", "verify-exec", f"--tasks={tasks}",
            f"--out={tmp_path / 'exec.jsonl'}", "--timeout=5",
        ], cfg=cfg)
    assert rc == 0
    assert seen["timeout"] == 5
    assert "WARNING" in capsys.readouterr().out


def test_mine_repairs_forwards_paths_and_switches(cfg, tmp_path, capsys):
    failures = tmp_path / "failures.jsonl"
    failures.write_text("{}")
    seen = {}
    tax = {"repaired": 1, "no_target": 0, "by_marker": {}, "by_tool": {}}

    def mine(cleaned, fails, out, **kwargs):
        seen.update(cleaned=cleaned, failures=fails, out=out, **kwargs)
        return 4, tax

    with stub_modules(**{
        "src.contrast": types.SimpleNamespace(mine_repairs=mine),
    }):
        rc = cli._dispatch([
            "cli", "mine-repairs", f"--cleaned={tmp_path / 'cleaned'}",
            f"--failures={failures}", f"--out={tmp_path / 'repairs.jsonl'}",
            "--include-commands", "--all-sessions",
        ], cfg=cfg)
    assert rc == 0
    assert seen["include_commands"] is True and seen["all_sessions"] is True
    assert seen["failures"] == str(failures)
    assert "4 contrastive repair pairs" in capsys.readouterr().out


def test_validate_classifier_defaults_and_overrides(cfg, capsys):
    seen = []
    with stub_modules(**{
        "src.validate_classifier": types.SimpleNamespace(
            build_sheet=lambda *a, **k: seen.append((a, k)) or 3),
    }):
        assert cli._dispatch(["cli", "validate-classifier"], cfg=cfg) == 0
        assert cli._dispatch(["cli", "validate-classifier", "--n-fail=2", "--n-ok=4"],
                             cfg=cfg) == 0
    assert seen[0][1] == {"n_fail": 15, "n_ok": 15}
    assert seen[1][1] == {"n_fail": 2, "n_ok": 4}
    assert "wrote 3 label-sheet rows" in capsys.readouterr().out


def test_dpo_forwards_pairs_model_output_and_dry_run(cfg, capsys):
    seen = {}
    with stub_modules(**{
        "src.dpo": types.SimpleNamespace(
            load_dpo_pairs=lambda path: [1, 2],
            train_dpo=lambda c, pairs, model, **kw: seen.update(
                cfg=c, pairs=pairs, model=model, **kw) or 9,
        ),
    }):
        rc = cli._dispatch([
            "cli", "dpo", "--model=/fake/model", "--pairs=/fake/pairs.jsonl",
            "--output-dir=/fake/out", "--dry-run", "--max-steps=3",
        ], cfg=cfg)
    assert rc == 9
    assert seen == {
        "cfg": cfg, "pairs": [1, 2], "model": "/fake/model",
        "output_dir": "/fake/out", "dry_run": True, "max_steps": 3,
    }


def test_decontaminate_writes_kept_rows_and_maps_contamination(cfg, tmp_path, capsys):
    train = tmp_path / "train.jsonl"
    bench = tmp_path / "bench.jsonl"
    train.write_text('{"id": "keep"}\n{"id": "drop"}\n')
    bench.write_text('{"id": "drop"}\n')
    out = tmp_path / "clean.jsonl"

    def decontaminate(rows, held):
        return [rows[0]], [rows[1]], {"status": "clean", "n_hits": 1}

    with stub_modules(**{
        "src.audit": types.SimpleNamespace(decontaminate=decontaminate),
    }):
        rc = cli._dispatch([
            "cli", "decontaminate", f"--train={train}", f"--bench={bench}",
            f"--out={out}",
        ], cfg=cfg)
    assert rc == 0
    assert [json.loads(line) for line in out.read_text().splitlines()] == [{"id": "keep"}]
    assert "train=2 -> kept=1 dropped=1 status=clean hits=1" in capsys.readouterr().out

    with stub_modules(**{
        "src.audit": types.SimpleNamespace(
            decontaminate=lambda rows, held: (rows, [], {"status": "contaminated", "n_hits": 2})),
    }):
        assert cli._dispatch([
            "cli", "decontaminate", f"--train={train}", f"--bench={bench}",
            f"--out={out}",
        ], cfg=cfg) == 3


# --------------------------------------------------------------------------- #
# _dispatch: model-adjacent wiring (drivers stubbed, no model is loaded)
# --------------------------------------------------------------------------- #
def test_eval_split_passes_held_out_and_verifies_partition(cfg, capsys):
    seen = {}
    result = SimpleNamespace(
        source_path="/fake/source", train_path="/fake/train", eval_path="/fake/eval")
    with stub_modules(**{
        "src.analyze": types.SimpleNamespace(
            benchmark_session_ids=lambda p: {"bench-1"}),
        "src.eval": types.SimpleNamespace(
            build_disjoint_partition=lambda *a, **kw: seen.update(kw) or result),
        "src.format_dataset": types.SimpleNamespace(
            verify_dataset=lambda p, held: {
                "status": "clean", "n_rows": 1, "n_sessions": 1, "leaked": []}),
    }):
        rc = cli._dispatch([
            "cli", "eval-split", "--label=ssd", "--frac=0.2", "--seed=9",
            "--source-path=/fake/source", "--out=/fake/out",
        ], cfg=cfg)
    assert rc == 0
    assert seen == {"frac": 0.2, "seed": 9, "label": "ssd", "held_out": {"bench-1"}}
    assert "holdout verify: clean" in capsys.readouterr().out


def test_eval_split_no_holdout_opt_out(cfg):
    seen = {}

    def forbidden(path):
        raise AssertionError("no holdout lookup expected")

    with stub_modules(**{
        "src.analyze": types.SimpleNamespace(benchmark_session_ids=forbidden),
        "src.eval": types.SimpleNamespace(
            build_disjoint_partition=lambda *a, **kw: seen.update(kw) or
            SimpleNamespace(source_path="", train_path="", eval_path="")),
    }):
        rc = cli._dispatch([
            "cli", "eval-split", "--label=x", "--no-holdout=1"], cfg=cfg)
    assert rc == 0
    assert seen["held_out"] == set()


def test_bench_compare_wires_drivers(cfg, capsys, monkeypatch):
    monkeypatch.setattr("src.train._detect_rocm", lambda: False)
    seen = []
    with stub_modules(**{
        "src.bench": types.SimpleNamespace(
            load_tasks=lambda path: ["task"],
            make_driver=lambda name, **kw: seen.append((name, kw)) or name,
            bench_compare=lambda *a: "comparison",
            format_bench_comparison=lambda comp: f"formatted:{comp}",
        ),
    }):
        rc = cli._dispatch([
            "cli", "bench-compare", "--base=/fake/base", "--adapter=/fake/adapter",
            "--tasks=/fake/tasks.jsonl",
        ], cfg=cfg)
    assert rc == 0
    assert seen == [
        ("local-chat", {"model_path": "/fake/base", "rocm": False}),
        ("subagent", {"model_path": "/fake/adapter"}),
    ]
    assert "formatted:comparison" in capsys.readouterr().out


@pytest.mark.parametrize("runner,extra,expected_name,expected_kwargs", [
    ("api-tools", ["--base-url=http://api.test", "--model=m"],
     "api-tools", {"base_url": "http://api.test", "model": "m", "api_key": ""}),
    ("lfm25", [],
     "lfm25", {"base_url": "http://127.0.0.1:8095", "model": "lfm2.5-1.2b-instruct"}),
    ("minicpm5", ["--api-model=other"],
     "minicpm5", {"base_url": "http://127.0.0.1:38899/v1", "model": "other", "api_key": ""}),
])
def test_bench_runner_defaults(cfg, monkeypatch, runner, extra, expected_name,
                               expected_kwargs):
    monkeypatch.setattr("src.train._detect_rocm", lambda: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MINICPM5_API_KEY", raising=False)
    seen = []
    with stub_modules(**{
        "src.drivers_api_tools": types.ModuleType("src.drivers_api_tools"),
        "src.drivers_lfm25": types.ModuleType("src.drivers_lfm25"),
        "src.drivers_localchat": types.ModuleType("src.drivers_localchat"),
        "src.subagent_minicpm5": types.ModuleType("src.subagent_minicpm5"),
        "src.bench": types.SimpleNamespace(
            load_tasks=lambda path: [],
            make_driver=lambda name, **kw: seen.append((name, kw)) or name,
            bench_suite=lambda *a: [],
            format_bench_results=lambda results: "ok",
        ),
    }):
        rc = cli._dispatch(["cli", "bench", f"--runner={runner}", *extra], cfg=cfg)
    assert rc == 0
    assert seen == [(expected_name, expected_kwargs)]


def test_bench_matrix_accepts_explicit_specs_json(cfg, capsys):
    seen = []
    with stub_modules(**{
        "src.drivers_api_tools": types.ModuleType("src.drivers_api_tools"),
        "src.drivers_lfm25": types.ModuleType("src.drivers_lfm25"),
        "src.drivers_localchat": types.ModuleType("src.drivers_localchat"),
        "src.bench": types.SimpleNamespace(
            load_tasks=lambda path: [],
            bench_matrix=lambda tasks, specs, rocm: seen.append(specs) or [],
            format_bench_matrix=lambda matrix: "matrix",
        ),
    }):
        rc = cli._dispatch([
            "cli", "bench-matrix", "--specs=[{\"name\": \"x\", \"runner\": \"api\"}]",
        ], cfg=cfg)
    assert rc == 0
    assert seen == [[{"name": "x", "runner": "api"}]]
    assert "matrix" in capsys.readouterr().out


def test_best_without_winner_returns_1(cfg, capsys, monkeypatch):
    monkeypatch.setattr("src.train._detect_rocm", lambda: False)
    with stub_modules(**{
        "src.eval": types.SimpleNamespace(
            evaluate_all=lambda *a, **kw: [],
            best_adapter=lambda results, metric: None,
            format_report=lambda results: "",
        ),
    }):
        rc = cli._dispatch(["cli", "best", "--metric=tool_exact"], cfg=cfg)
    assert rc == 1
    assert "no finished adapters found" in capsys.readouterr().out


def test_manifest_forwards_repeated_flags(cfg, capsys):
    seen = {}
    with stub_modules(**{
        "src.manifest": types.SimpleNamespace(
            build_manifest=lambda **kw: seen.update(kw) or {
                "evaluation": {"contamination": {"status": "not_checked"}}},
            write_manifest=lambda path, manifest: path,
        ),
    }):
        rc = cli._dispatch([
            "cli", "manifest", "--out=/fake/manifest.json",
            "--dataset=a", "--dataset=b", "--config=c.yaml",
        ], cfg=cfg)
    assert rc == 0
    assert seen["datasets"] == ["a", "b"]
    assert seen["config_paths"] == ["c.yaml"]
    assert seen["argv"][1] == "manifest"
    assert "atomically wrote /fake/manifest.json" in capsys.readouterr().out


def test_all_runs_pipeline_in_order(cfg, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cfg, "ensure_dirs", lambda: calls.append("ensure_dirs"))
    modules = {}
    for name, label in (
        ("src.extract_opencode", "extract"),
        ("src.extract_hermes", "hermes"),
        ("src.clean", "clean"),
        ("src.format_dataset", "format"),
    ):
        modules[name] = types.SimpleNamespace(
            main=lambda *a, _label=label, **k: calls.append(_label) or 1)
    with stub_modules(**modules):
        rc = cli._dispatch(["cli", "all"], cfg=cfg)
    assert rc == 0
    assert calls == ["ensure_dirs", "extract", "hermes", "clean", "format",
                     "format", "format"]
    assert "extraction -> cleaning -> formatting complete" in capsys.readouterr().out


def test_harvest_plan_defaults_and_explicit_min_new(cfg, capsys):
    seen = []
    plan = SimpleNamespace(should_harvest=True, should_train=False, total_new=12,
                           batch_labels=["a"], harvest_labels=["b"], reason="enough")
    with stub_modules(**{
        "src.harvest": types.SimpleNamespace(
            plan_harvest=lambda c, min_new_sessions: seen.append(min_new_sessions) or plan),
    }):
        assert cli._dispatch(["cli", "harvest-plan"], cfg=cfg) == 0
        assert cli._dispatch(["cli", "harvest-plan", "--min-new=7"], cfg=cfg) == 0
    assert seen == [50, 7]
    assert "should_harvest=True should_train=False" in capsys.readouterr().out
