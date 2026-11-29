"""Tests for src.eval (tool-call parsing, scoring, held-out split)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.eval import (build_disjoint_partition, build_held_out, parse_tool_calls,
                      score_tool_calls)

SEP = "\\u276E\\u276E\\u276E"


def _tc(name, args, body=""):
    return (
        f'<tool_call name="{name}" call_id="c1">\n'
        f'{json.dumps(args)}\n{SEP}\n<tool_result>{body}</tool_result>'
    )


def test_parse_tool_calls_basic():
    text = "pre " + _tc("read", {"filePath": "/a.py", "limit": 10}) + " then " + _tc("bash", {"command": "ls"})
    calls = parse_tool_calls(text)
    assert len(calls) == 2
    assert calls[0]["name"] == "read"
    assert calls[0]["args"] == {"filePath": "/a.py", "limit": 10}
    assert calls[1]["name"] == "bash"


def test_parse_tool_calls_literal_sep():
    # The dataset separator is the literal backslash-escaped form, NOT the
    # real U+276E char. Ensure the parser matches the literal text.
    text = _tc("grep", {"pattern": "x"})
    assert len(parse_tool_calls(text)) == 1


def test_parse_tool_calls_malformed_args():
    text = '<tool_call name="bad" call_id="x">\nnot json\n' + SEP + '\n<tool_result></tool_result>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "bad"
    assert calls[0]["args"] is None


def test_score_exact_match():
    pred = _tc("read", {"filePath": "/a.py", "limit": 10})
    gold = _tc("read", {"filePath": "/a.py", "limit": 10})
    s = score_tool_calls(pred, gold)
    assert s.total == 1
    assert s.name_correct == 1
    assert s.exact == 1
    assert s.partial == 1


def test_score_partial_match():
    # pred has extra key; gold args are a subset -> partial but not exact
    pred = _tc("read", {"filePath": "/a.py", "limit": 10, "extra": 1})
    gold = _tc("read", {"filePath": "/a.py", "limit": 10})
    s = score_tool_calls(pred, gold)
    assert s.name_correct == 1
    assert s.exact == 0
    assert s.partial == 1


def test_score_wrong_name():
    pred = _tc("grep", {"pattern": "x"})
    gold = _tc("read", {"filePath": "/a.py"})
    s = score_tool_calls(pred, gold)
    assert s.name_correct == 0
    assert s.exact == 0
    assert s.partial == 0


def test_build_held_out(tmp_path):
    d = tmp_path / "datasets"
    d.mkdir()
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(100)]
    (d / "train.ssd.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = build_held_out(str(d), "ssd", frac=0.1, seed=1)
    held = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert len(held) == 10
    # deterministic: same seed -> same split
    out2 = build_held_out(str(d), "ssd", frac=0.1, seed=1)
    h2 = [json.loads(l) for l in out2.read_text().splitlines() if l.strip()]
    assert [json.dumps(r) for r in held] == [json.dumps(r) for r in h2]


def test_disjoint_partition_is_deterministic_and_does_not_mutate_source(tmp_path):
    src = tmp_path / "train.focused.jsonl"
    rows = [{"id": i, "messages": [{"role": "user", "content": f"q{i}"}]}
            for i in range(20)]
    rows.append(rows[3].copy())  # duplicate content must remain on one side
    original = "\n".join(json.dumps(r) for r in rows) + "\n"
    src.write_text(original)
    first = build_disjoint_partition(src, tmp_path / "run-a", frac=0.2, seed=7)
    second = build_disjoint_partition(src, tmp_path / "run-b", frac=0.2, seed=7)

    assert src.read_text() == original
    assert first.train_path.read_bytes() == second.train_path.read_bytes()
    assert first.eval_path.read_bytes() == second.eval_path.read_bytes()
    train = {json.dumps(r, sort_keys=True) for r in first.train_rows}
    held = {json.dumps(r, sort_keys=True) for r in first.eval_rows}
    assert train.isdisjoint(held)
    assert first.source_sha256
    assert first.contamination["status"] == "clean"


def test_evaluate_baseline_propagates_loss_only(monkeypatch):
    import src.eval as E
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        return E.EvalResult(label="x", adapter="base")

    monkeypatch.setattr(E, "evaluate", fake)
    E.evaluate_baseline("base", "held.jsonl", loss_only=True)
    assert seen["loss_only"] is True


def test_evaluate_all_and_report(monkeypatch, tmp_path):
    """evaluate_all should skip un-trained adapters but still report the base
    baseline, and format_report should render a table. GPU-free via a fake eval."""
    import src.eval as E

    (tmp_path / "toolcall-v5-3b-ssd").mkdir()
    (tmp_path / "toolcall-v5-3b-ssd" / "adapter_config.json").write_text("{}")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "held-out-ssd.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "q"},
                                  {"role": "assistant", "content": "a"}]}) + "\n"
    )
    (eval_dir / "held-out-combined.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "q2"},
                                  {"role": "assistant", "content": "a2"}]}) + "\n"
    )

    def fake_evaluate(adapter_path, base_model, held_out_path, rocm=False,
                      max_seq=8192, gen_max_tokens=512, loss_only=False):
        r = E.EvalResult(label="x", adapter=adapter_path)
        r.loss = 1.23 if "ssd" in adapter_path else 2.34
        r.n_held_out = 1
        return r

    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    monkeypatch.setattr(E, "evaluate_baseline",
                        lambda *a, **k: E.EvalResult(label="x", adapter="base", n_held_out=1, loss=3.0))

    results = E.evaluate_all("base-model", str(tmp_path), str(eval_dir), rocm=False)
    # ssd adapter + base(ssd) + base(combined) = 3 rows
    assert len(results) == 3
    adapters = {r.adapter for r in results}
    assert any("ssd" in a for a in adapters)
    assert sum(1 for r in results if r.adapter == "base") == 2

    report = E.format_report(results)
    assert "adapter" in report and "loss" in report


def test_loss_only_skips_generation(monkeypatch, tmp_path):
    """When loss_only=True the model.generate path is not exercised (no GPU
    contention with training)."""
    import torch

    import src.eval as E

    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"messages": [{"role": "user", "content": "q"},
                                              {"role": "assistant", "content": "a"}]}) + "\n")

    class StubTok:
        def __call__(self, *a, **k):
            class _T:
                input_ids = torch.zeros((1, 2), dtype=torch.long)
            return _T()
        def apply_chat_template(self, *a, **k):
            return ""

    class StubModel:
        device = "cpu"
        def __call__(self, ids, labels=None):
            class _O:
                loss = torch.tensor(0.5)
            return _O()
        def eval(self):
            pass
        def generate(self, *a, **k):
            raise AssertionError("generate must not be called in loss_only mode")

    monkeypatch.setattr(E, "load_model_and_tokenizer",
                        lambda *a, **k: (StubModel(), StubTok()))
    res = E.evaluate("adapter", "base", str(held), rocm=False, loss_only=True)
    assert res.loss == 0.5
    assert res.tool.total == 0


def test_check_evidence():
    from src.eval import _check_evidence
    # a generated assistant turn that read the expected file and grepped
    gen = ('Let me read /home/scott/git/portfolio-management/run_production.py. '
           '<tool_call name="read" call_id="x"> {"filePath": "/home/scott/git/portfolio-management/run_production.py"} '
           '\\u276E\\u276E\\u276E <tool_result>port=8002</tool_result> The port is 8002.')
    checks = [
        {"kind": "path", "expect": "/home/scott/git/portfolio-management/run_production.py"},
        {"kind": "tool", "expect": "read"},
        {"kind": "substring", "expect": "port"},
    ]
    passed, total, detail = _check_evidence(gen, checks)
    assert total == 3 and passed == 3

    # wrong tool used -> tool check fails
    gen2 = 'I will grep for that. <tool_call name="grep" call_id="y"> {"pattern": "x"} \\u276E\\u276E\\u276E <tool_result></tool_result>'
    checks2 = [{"kind": "tool", "expect": "read"}]
    p2, t2, _ = _check_evidence(gen2, checks2)
    assert t2 == 1 and p2 == 0


def test_load_probe_set(tmp_path):
    from src.eval import load_probe_set
    p = tmp_path / "probe.jsonl"
    p.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}],
                              "checks": [{"kind": "substring", "expect": "q"}]}) + "\n")
    probes = load_probe_set(str(p))
    assert len(probes) == 1
    assert probes[0]["checks"][0]["expect"] == "q"


def test_load_probe_set_label_filter(tmp_path):
    from src.eval import load_probe_set
    p = tmp_path / "probe.jsonl"
    rows = [
        {"label": "ssd", "messages": [{"role": "user", "content": "a"}],
         "checks": [{"kind": "substring", "expect": "a"}]},
        {"label": "nas5-main", "messages": [{"role": "user", "content": "b"}],
         "checks": [{"kind": "substring", "expect": "b"}]},
        {"messages": [{"role": "user", "content": "c"}],
         "checks": [{"kind": "substring", "expect": "c"}]},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    # no label -> all 3
    assert len(load_probe_set(str(p))) == 3
    # scoped -> only that label's rows + the unlabeled generic one
    scoped = load_probe_set(str(p), label="ssd")
    assert [r["messages"][0]["content"] for r in scoped] == ["a", "c"]
    nas = load_probe_set(str(p), label="nas5-main")
    assert [r["messages"][0]["content"] for r in nas] == ["b", "c"]


def test_best_adapter_and_report(tmp_path):
    from src.eval import EvalResult, ToolCallScore, best_adapter, write_report
    base = EvalResult(label="base", adapter="base", loss=3.0, n_held_out=5)
    a1 = EvalResult(label="ssd", adapter="ssd", loss=1.2, n_held_out=5)
    a2 = EvalResult(label="nas5", adapter="nas5", loss=0.9, n_held_out=5)
    t = ToolCallScore(); t.total = 1; t.exact = 1
    a2.tool = t
    results = [base, a1, a2]

    assert best_adapter(results, "loss").adapter == "nas5"
    assert best_adapter(results, "tool_exact").adapter == "nas5"
    assert best_adapter([base], "loss") is None

    path = write_report(results, out_dir=str(tmp_path), tag="t")
    assert path.endswith(".md")
    import os
    assert os.path.exists(path)
    assert os.path.exists(path.replace(".md", ".json"))


def test_sanity_check_adapters(monkeypatch, tmp_path):
    import src.eval as E
    from src.eval import sanity_check_adapters
    (tmp_path / "toolcall-v5-3b-ssd").mkdir()
    (tmp_path / "toolcall-v5-3b-ssd" / "adapter_config.json").write_text("{}")
    # no adapter_config for nas5 -> "missing"

    import torch
    class StubTok:
        def __call__(self, *a, **k):
            class _T:
                input_ids = torch.zeros((1, 1), dtype=torch.long)
            return _T()
    class StubOut:
        logits = object()
    class StubModel:
        device = "cpu"
        def __call__(self, ids, labels=None):
            return StubOut()
        def eval(self):
            pass

    monkeypatch.setattr(E, "load_model_and_tokenizer",
                        lambda *a, **k: (StubModel(), StubTok()))
    status = sanity_check_adapters("base", str(tmp_path), ["ssd", "nas5"], rocm=False)
    assert status["ssd"] == "ok"
    assert status["nas5"] == "missing"


def test_merge_adapter(monkeypatch, tmp_path):
    """merge_adapter should fuse the LoRA into base and save a standalone model.
    GPU-free via stubbed transformers/peft."""
    import src.merge as M
    from src import training_admission as A

    # Synthetic headroom + non-xwing host: the hermetic merge test must not
    # depend on this machine's real RAM or local inference inventory.
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {M.MIN_MERGE_AVAILABLE_KIB + 1024} kB\n")
    monkeypatch.setattr(A, "MEMINFO", meminfo)
    monkeypatch.setattr(A.socket, "gethostname", lambda: "test-host")

    (tmp_path / "toolcall-v5-3b-ssd").mkdir()
    (tmp_path / "toolcall-v5-3b-ssd" / "adapter_config.json").write_text("{}")

    class StubTok:
        def save_pretrained(self, *a, **k):
            pass
    class StubMerged:
        def save_pretrained(self, *a, **k):
            pass
    class StubPeft:
        def merge_and_unload(self):
            return StubMerged()
    class StubBase:
        pass

    import sys
    import types

    # Stub the ENTIRE peft module: importing real peft after monkeypatching
    # transformers attributes trips peft's own transformers dependency chain
    # (auto_factory GenerationMixin re-import) inside pytest. The test is
    # hermetic otherwise — keep it that way.
    stub_peft_mod = types.ModuleType("peft")
    stub_peft_mod.PeftModel = type(
        "P", (), {"from_pretrained": staticmethod(lambda *a, **k: StubPeft())})
    monkeypatch.setitem(sys.modules, "peft", stub_peft_mod)

    # Hermetic transformers stub too: nothing imported the real one yet, and
    # merge_adapter only touches these two names.
    stub_tf = types.ModuleType("transformers")
    stub_tf.AutoModelForCausalLM = type(
        "M", (), {"from_pretrained": staticmethod(lambda *a, **k: StubBase())})
    stub_tf.AutoTokenizer = type(
        "T", (), {"from_pretrained": staticmethod(lambda *a, **k: StubTok())})
    monkeypatch.setitem(sys.modules, "transformers", stub_tf)

    out = tmp_path / "merged"
    res = M.merge_adapter(str(tmp_path / "toolcall-v5-3b-ssd"), "base", str(out), rocm=False)
    assert res == str(out)
    assert out.exists()


def test_compare_probes_and_format(tmp_path, monkeypatch):
    import os

    from src import eval as EV

    class PR:
        def __init__(self, adapter, passed, total, n):
            self.adapter = adapter
            self.checks_passed = passed
            self.checks_total = total
            self.n_probes = n
            self._rate = passed / total if total else 0.0
        @property
        def check_rate(self):
            return self._rate
        def as_dict(self):
            return {"adapter": self.adapter, "check_rate": self._rate}

    (tmp_path / "toolcall-v5-3b-ssd").mkdir(parents=True)
    (tmp_path / "toolcall-v5-3b-ssd" / "adapter_config.json").write_text("{}")
    (tmp_path / "toolcall-v5-3b-nas5-main").mkdir(parents=True)
    (tmp_path / "toolcall-v5-3b-nas5-main" / "adapter_config.json").write_text("{}")
    (tmp_path / "probe.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "q"}],
                    "checks": [{"kind": "substring", "expect": "q"}]}) + "\n")

    def fake_grade(adapter_path, base_model, probe_path, rocm=False,
                   max_seq=8192, gen_max_tokens=512, label=None):
        if adapter_path == "base":
            return PR("base", 1, 4, 4)
        name = os.path.basename(adapter_path)
        if "ssd" in name:
            return PR(name, 3, 4, 4)
        return PR(name, 2, 4, 4)

    monkeypatch.setattr(EV, "grade_probe", fake_grade)
    monkeypatch.setattr(EV, "grade_probe_baseline",
                        lambda *a, **k: fake_grade("base", *a, **k))

    results = EV.compare_probes(str(tmp_path), "base", "probe.jsonl",
                                ["ssd", "nas5-main"], rocm=False)
    # base + 2 finished adapters
    assert len(results) == 3
    assert results[0].adapter == "base"
    # skipped labels with no adapter_config.json are omitted
    md = EV.format_probe_comparison(results)
    assert "base" in md and "ssd" in md and "nas5-main" in md
    assert "75.0%" in md  # ssd 3/4


# ── benchmark holdout + provenance through the partition ─────────────────────

def _dataset(path, n, prefix, sessions=None):
    from src.format_dataset import _write_dataset
    rows = [{"messages": [{"role": "user", "content": f"{prefix}-{i}"}]}
            for i in range(n)]
    _write_dataset(str(path), rows, sessions or [f"s_{prefix}_{i}" for i in range(n)])
    return path


def test_partition_drops_held_out_benchmark_sessions(tmp_path):
    from src.eval import build_disjoint_partition
    src = _dataset(tmp_path / "train.x.jsonl", 20, "x")
    r = build_disjoint_partition(src, tmp_path / "out", frac=0.3, seed=1,
                                 label="x", held_out={"s_x_4", "s_x_7"})
    from src.format_dataset import read_provenance
    sids = read_provenance(r.train_path) + read_provenance(r.eval_path)
    assert "s_x_4" not in sids and "s_x_7" not in sids
    assert len(r.train_rows) + len(r.eval_rows) == 18


def test_partition_writes_provenance_for_both_halves(tmp_path):
    from src.eval import build_disjoint_partition
    from src.format_dataset import read_provenance
    src = _dataset(tmp_path / "train.x.jsonl", 20, "x")
    r = build_disjoint_partition(src, tmp_path / "out", frac=0.3, seed=1, label="x")
    for path, rows in ((r.train_path, r.train_rows), (r.eval_path, r.eval_rows)):
        sids = read_provenance(path)
        assert sids is not None and len(sids) == len(rows)


def test_partition_warns_when_source_has_no_provenance(tmp_path, capsys):
    from src.eval import build_disjoint_partition
    src = tmp_path / "train.x.jsonl"
    src.write_text('{"messages": [{"role": "user", "content": "a"}]}\n'
                   '{"messages": [{"role": "user", "content": "b"}]}\n')
    build_disjoint_partition(src, tmp_path / "out", frac=0.5, seed=1, label="x")
    assert "no provenance sidecar" in capsys.readouterr().out


def test_partition_rejects_mismatched_provenance(tmp_path):
    from src.eval import build_disjoint_partition
    from src.format_dataset import _write_dataset
    src = _dataset(tmp_path / "train.x.jsonl", 5, "x")
    # grow the dataset behind the sidecar's back
    with src.open("a") as f:
        f.write('{"messages": [{"role": "user", "content": "extra"}]}\n')
    with pytest.raises(ValueError, match="provenance has"):
        build_disjoint_partition(src, tmp_path / "out", frac=0.5, seed=1, label="x")


def test_partition_result_is_clean_after_holdout(tmp_path):
    from src.eval import build_disjoint_partition
    from src.format_dataset import verify_dataset
    src = _dataset(tmp_path / "train.x.jsonl", 20, "x")
    r = build_disjoint_partition(src, tmp_path / "out", frac=0.3, seed=1,
                                 label="x", held_out={"s_x_1"})
    assert verify_dataset(r.train_path, {"s_x_1"})["status"] == "clean"


# ── future-run partition builder: contract, manifest and edge cases ───────────

def _raw_jsonl(path, rows):
    """Write plain JSONL (no provenance sidecar) for partition-only tests."""
    path = Path(path)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def _canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def test_partition_rejects_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset not found"):
        build_disjoint_partition(tmp_path / "absent.jsonl", tmp_path / "out")


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_partition_rejects_out_of_range_fraction(tmp_path, frac):
    src = _raw_jsonl(tmp_path / "train.x.jsonl", [{"id": i} for i in range(4)])
    with pytest.raises(ValueError, match="held-out fraction"):
        build_disjoint_partition(src, tmp_path / "out", frac=frac)


def test_partition_rejects_source_with_one_distinct_example(tmp_path):
    src = _raw_jsonl(tmp_path / "train.x.jsonl", [{"id": 0}] * 4)
    with pytest.raises(ValueError, match="at least two distinct"):
        build_disjoint_partition(src, tmp_path / "out", frac=0.5)


def test_partition_manifest_matches_result_and_source(tmp_path):
    rows = [{"id": i, "messages": [{"role": "user", "content": f"q{i}"}]}
            for i in range(20)]
    src = _raw_jsonl(tmp_path / "train.x.jsonl", rows)
    out = tmp_path / "out"
    r = build_disjoint_partition(src, out, frac=0.25, seed=3, label="x")
    manifest = json.loads((out / "partition.json").read_text())

    assert manifest["source"] == str(src.resolve())
    assert manifest["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert manifest["source_sha256"] == r.source_sha256
    assert manifest["seed"] == 3
    assert manifest["requested_fraction"] == 0.25
    assert manifest["n_source"] == 20
    assert manifest["n_train"] == len(r.train_rows)
    assert manifest["n_eval"] == len(r.eval_rows)
    assert manifest["n_train"] + manifest["n_eval"] == manifest["n_source"]
    assert manifest["train_path"] == str(r.train_path)
    assert manifest["eval_path"] == str(r.eval_path)
    assert manifest["contamination"] == {"status": "clean", "overlap_count": 0}
    assert r.train_path.is_file() and r.eval_path.is_file()
    assert _rows(r.train_path) == r.train_rows
    assert _rows(r.eval_path) == r.eval_rows


def test_partition_keeps_duplicate_rows_on_one_side(tmp_path):
    base = [{"id": i, "content": f"value-{i}"} for i in range(8)]
    rows = base + [base[1].copy(), base[4].copy(), base[1].copy()]
    src = _raw_jsonl(tmp_path / "train.x.jsonl", rows)
    r = build_disjoint_partition(src, tmp_path / "out", frac=0.5, seed=11)

    sides = {}
    for row in r.train_rows:
        sides.setdefault(_canonical(row), set()).add("train")
    for row in r.eval_rows:
        sides.setdefault(_canonical(row), set()).add("eval")
    assert all(len(seen) == 1 for seen in sides.values())
    assert len(r.train_rows) + len(r.eval_rows) == len(rows)


def test_partition_preserves_source_order_in_both_halves(tmp_path):
    rows = [{"id": i} for i in range(12)]
    src = _raw_jsonl(tmp_path / "train.x.jsonl", rows)
    r = build_disjoint_partition(src, tmp_path / "out", frac=0.4, seed=2)
    train_ids = [row["id"] for row in r.train_rows]
    eval_ids = [row["id"] for row in r.eval_rows]
    assert train_ids == sorted(train_ids)
    assert eval_ids == sorted(eval_ids)
    assert sorted(train_ids + eval_ids) == list(range(12))
    assert [row["id"] for row in _rows(r.train_path)] == train_ids
    assert [row["id"] for row in _rows(r.eval_path)] == eval_ids


def test_partition_seed_changes_the_holdout(tmp_path):
    src = _raw_jsonl(tmp_path / "train.x.jsonl", [{"id": i} for i in range(20)])
    first = build_disjoint_partition(src, tmp_path / "a", frac=0.25, seed=1)
    second = build_disjoint_partition(src, tmp_path / "b", frac=0.25, seed=2)
    assert {row["id"] for row in first.eval_rows} != {row["id"] for row in second.eval_rows}


@pytest.mark.parametrize("frac", [0.01, 0.99])
def test_partition_keeps_both_halves_nonempty_at_extreme_fractions(tmp_path, frac):
    src = _raw_jsonl(tmp_path / "train.x.jsonl", [{"id": i} for i in range(6)])
    r = build_disjoint_partition(src, tmp_path / "out", frac=frac, seed=5)
    assert r.train_rows and r.eval_rows
    assert r.contamination["status"] == "clean"


def test_partition_label_is_inferred_from_source_name(tmp_path):
    rows = [{"id": i} for i in range(4)]
    src = _raw_jsonl(tmp_path / "train.focused.jsonl", rows)
    root = tmp_path / "out"
    inferred = build_disjoint_partition(src, root, frac=0.5, seed=1)
    explicit = build_disjoint_partition(src, root, frac=0.5, seed=1, label="other")

    assert inferred.train_path == root / "datasets" / "train.focused.jsonl"
    assert inferred.eval_path == root / "eval" / "held-out-focused.jsonl"
    assert explicit.train_path == root / "datasets" / "train.other.jsonl"
    assert explicit.eval_path == root / "eval" / "held-out-other.jsonl"


def test_partition_rerun_replaces_outputs_without_temp_files(tmp_path):
    src = _raw_jsonl(tmp_path / "train.x.jsonl", [{"id": i} for i in range(10)])
    root = tmp_path / "out"
    first = build_disjoint_partition(src, root, frac=0.3, seed=8, label="x")
    expected_train = first.train_path.read_bytes()
    expected_eval = first.eval_path.read_bytes()
    expected_manifest = (root / "partition.json").read_bytes()
    first.train_path.write_text("stale content\n")

    second = build_disjoint_partition(src, root, frac=0.3, seed=8, label="x")
    assert second.train_path.read_bytes() == expected_train
    assert second.eval_path.read_bytes() == expected_eval
    assert (root / "partition.json").read_bytes() == expected_manifest
    assert list(root.rglob("*.tmp")) == []


def test_partition_preserves_utf8_content(tmp_path):
    rows = [{"id": 0, "content": "héllo ❯"}, {"id": 1, "content": "sëcond ❮"}]
    src = _raw_jsonl(tmp_path / "train.x.jsonl", rows)
    r = build_disjoint_partition(src, tmp_path / "out", frac=0.5, seed=1)
    assert "héllo ❯" in r.train_path.read_text() + r.eval_path.read_text()
    assert "sëcond ❮" in r.train_path.read_text() + r.eval_path.read_text()
    assert {_canonical(row) for row in r.train_rows + r.eval_rows} == {
        _canonical(row) for row in rows}


def test_build_held_out_defaults_to_future_runs_dir(tmp_path):
    d = tmp_path / "datasets"
    d.mkdir()
    _dataset(d / "train.ssd.jsonl", 10, "ssd")
    out = build_held_out(str(d), "ssd", frac=0.2, seed=5)
    expected = d.parent / "future-runs" / "ssd-seed5" / "eval" / "held-out-ssd.jsonl"
    assert out == expected
    assert out.is_file()
