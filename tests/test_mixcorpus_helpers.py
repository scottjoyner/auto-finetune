"""Hermetic tests for src.mixcorpus helpers and its pure blend math.

The companion test_mixcorpus.py exercises mix_corpus through real temp files;
these tests replace open(), the atomic rename and the format_dataset
provenance hooks with in-memory stand-ins so the helper logic can be checked
in isolation -- no filesystem, sidecar or external service involved.
"""
from __future__ import annotations

import io
import json

import pytest

from src import format_dataset as FD
from src import mixcorpus as MC


class _Capture(io.StringIO):
    """StringIO that hands its final text to ``on_close`` when closed."""

    def __init__(self, on_close=None):
        super().__init__()
        self._on_close = on_close

    def close(self):
        if self._on_close is not None:
            self._on_close(self.getvalue())
        super().close()


class _MemFS:
    """In-memory stand-in for open()/os.replace() used by mix_corpus."""

    def __init__(self, files=None):
        self.files = dict(files or {})
        self.writes: dict[str, str] = {}

    def open(self, path, mode="r", *args, **kwargs):
        path = str(path)
        if "w" in mode:
            return _Capture(lambda text, p=path: self.writes.__setitem__(p, text))
        return io.StringIO(self.files[path])

    def replace(self, src, dst):
        self.writes[str(dst)] = self.writes.pop(str(src), "")


@pytest.fixture
def hermetic(monkeypatch):
    """Install in-memory I/O + provenance hooks; return (fs, written_sids)."""
    def _install(files=None, sids=None):
        fs = _MemFS(files)
        written: dict[str, list[str]] = {}
        monkeypatch.setattr(MC, "open", fs.open, raising=False)
        monkeypatch.setattr(MC.os, "replace", fs.replace)
        monkeypatch.setattr(FD, "read_provenance", lambda p: (sids or {}).get(str(p)))
        monkeypatch.setattr(
            FD, "write_provenance",
            lambda p, rows: written.__setitem__(str(p), list(rows)),
        )
        return fs, written
    return _install


def _jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _tool_rows(n):
    return [{"messages": [{"role": "user", "content": f"t{i}"}]} for i in range(n)]


def _gen_rows(n):
    return [{"messages": [{"role": "user", "content": f"g{i}"}]} for i in range(n)]


def _sids(prefix, n):
    return [f"{prefix}{i}" for i in range(n)]


# --- _load_jsonl ---------------------------------------------------------

def test_load_jsonl_parses_each_line(hermetic):
    hermetic({"in.jsonl": '{"a": 1}\n{"a": 2}\n'})
    assert MC._load_jsonl("in.jsonl") == [{"a": 1}, {"a": 2}]


def test_load_jsonl_skips_blank_lines(hermetic):
    hermetic({"in.jsonl": ' \n{"a": 1}\n\n\t\n{"b": 2}\n'})
    assert MC._load_jsonl("in.jsonl") == [{"a": 1}, {"b": 2}]


def test_load_jsonl_strips_padding(hermetic):
    hermetic({"in.jsonl": '   {"a": "x"}   \n'})
    assert MC._load_jsonl("in.jsonl") == [{"a": "x"}]


def test_load_jsonl_empty(hermetic):
    hermetic({"in.jsonl": ""})
    assert MC._load_jsonl("in.jsonl") == []


def test_load_jsonl_preserves_unicode_and_nesting(hermetic):
    hermetic({"in.jsonl": '{"messages": [{"content": "café ☕"}]}\n'})
    assert MC._load_jsonl("in.jsonl") == [
        {"messages": [{"content": "café ☕"}]}]


# --- _provenance_for -----------------------------------------------------

def test_provenance_for_matching_sidecar(hermetic):
    hermetic(sids={"in.jsonl": ["s0", "s1"]})
    assert MC._provenance_for("in.jsonl", 2) == ["s0", "s1"]


def test_provenance_for_missing_sidecar(hermetic):
    hermetic(sids={})
    assert MC._provenance_for("in.jsonl", 3) == ["", "", ""]


def test_provenance_for_drifted_sidecar(hermetic):
    """A sidecar shorter/longer than the file is discarded, not partly used."""
    hermetic(sids={"in.jsonl": ["only-one"]})
    assert MC._provenance_for("in.jsonl", 3) == ["", "", ""]


def test_provenance_for_zero_rows(hermetic):
    hermetic(sids={"in.jsonl": ["s0"]})
    assert MC._provenance_for("in.jsonl", 0) == []


# --- pure blend math (hermetic mix_corpus) -------------------------------

def test_blend_target_count_follows_ratio(hermetic, capsys):
    _, written = hermetic(
        {"tool.jsonl": _jsonl(_tool_rows(10)), "gen.jsonl": _jsonl(_gen_rows(20))},
        {"tool.jsonl": _sids("t", 10), "gen.jsonl": _sids("g", 20)},
    )
    n_tool, n_gen = MC.mix_corpus(
        "tool.jsonl", "out.jsonl", ["gen.jsonl"], general_ratio=0.25, seed=1)
    # n_target = int(10 * 0.25 / 0.75) == 3
    assert (n_tool, n_gen) == (10, 3)
    assert len(written["out.jsonl"]) == 13
    assert "held out" not in capsys.readouterr().out


def test_blend_takes_all_general_when_target_exceeds_supply(hermetic):
    fs, written = hermetic(
        {"tool.jsonl": _jsonl(_tool_rows(10)), "gen.jsonl": _jsonl(_gen_rows(2))},
        {"tool.jsonl": _sids("t", 10), "gen.jsonl": ["g0", "g1"]},
    )
    n_tool, n_gen = MC.mix_corpus(
        "tool.jsonl", "out.jsonl", ["gen.jsonl"], general_ratio=0.5, seed=1)
    assert (n_tool, n_gen) == (10, 2)
    out_rows = [json.loads(line) for line in fs.writes["out.jsonl"].splitlines()]
    assert {r["messages"][0]["content"] for r in out_rows} >= {"g0", "g1"}
    assert set(written["out.jsonl"]) == set(_sids("t", 10)) | {"g0", "g1"}


def test_blend_aggregates_multiple_general_sources(hermetic):
    fs, written = hermetic(
        {
            "tool.jsonl": _jsonl(_tool_rows(4)),
            "g1.jsonl": _jsonl(_gen_rows(3)),
            "g2.jsonl": _jsonl([{"messages": [{"content": "g2-only"}]}]),
        },
        {
            "tool.jsonl": _sids("t", 4),
            "g1.jsonl": ["a", "b", "c"],
            "g2.jsonl": ["d"],
        },
    )
    n_tool, n_gen = MC.mix_corpus(
        "tool.jsonl", "out.jsonl", ["g1.jsonl", "g2.jsonl"],
        general_ratio=0.5, seed=1)
    assert (n_tool, n_gen) == (4, 4)
    assert set(written["out.jsonl"]) == set(_sids("t", 4)) | {"a", "b", "c", "d"}


def test_blend_with_no_general_sources(hermetic):
    _, written = hermetic(
        {"tool.jsonl": _jsonl(_tool_rows(3))},
        {"tool.jsonl": _sids("t", 3)},
    )
    assert MC.mix_corpus("tool.jsonl", "out.jsonl", [], general_ratio=0.5) == (3, 0)
    assert set(written["out.jsonl"]) == set(_sids("t", 3))


def test_blend_is_deterministic_for_a_seed(hermetic):
    files = {"tool.jsonl": _jsonl(_tool_rows(12)), "gen.jsonl": _jsonl(_gen_rows(12))}
    sids = {"tool.jsonl": _sids("t", 12), "gen.jsonl": _sids("g", 12)}
    fs1, w1 = hermetic(files, sids)
    MC.mix_corpus("tool.jsonl", "out.jsonl", ["gen.jsonl"], general_ratio=0.5, seed=42)
    fs2, w2 = hermetic(files, sids)
    MC.mix_corpus("tool.jsonl", "out.jsonl", ["gen.jsonl"], general_ratio=0.5, seed=42)
    assert fs1.writes["out.jsonl"] == fs2.writes["out.jsonl"]
    assert w1 == w2


def test_blend_excludes_sessions_and_reports_holdout(hermetic, capsys):
    fs, written = hermetic(
        {"tool.jsonl": _jsonl(_tool_rows(6)), "gen.jsonl": _jsonl(_gen_rows(6))},
        {"tool.jsonl": _sids("t", 6), "gen.jsonl": _sids("g", 6)},
    )
    n_tool, n_gen = MC.mix_corpus(
        "tool.jsonl", "out.jsonl", ["gen.jsonl"], general_ratio=0.5, seed=1,
        exclude={"t3", "g4"})
    out = capsys.readouterr().out
    assert "[mix] held out 2 benchmark session(s)" in out
    assert "t3" not in written["out.jsonl"]
    assert "g4" not in written["out.jsonl"]
    assert '"content": "t3"' not in fs.writes["out.jsonl"]
    assert '"content": "g4"' not in fs.writes["out.jsonl"]
    assert len(written["out.jsonl"]) == n_tool + n_gen - 2 == 10


def test_blend_writes_utf8_rows(hermetic):
    fs, _ = hermetic(
        {
            "tool.jsonl": _jsonl([{"messages": [{"content": "café"}]}]),
            "gen.jsonl": _jsonl([{"messages": [{"content": "☕"}]}]),
        },
        {"tool.jsonl": ["t0"], "gen.jsonl": ["g0"]},
    )
    MC.mix_corpus("tool.jsonl", "out.jsonl", ["gen.jsonl"], general_ratio=0.5, seed=1)
    text = fs.writes["out.jsonl"]
    assert "café" in text and "☕" in text
    assert "\\u00e9" not in text


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.5])
def test_blend_rejects_out_of_range_ratio(hermetic, ratio):
    fs, written = hermetic({"tool.jsonl": _jsonl(_tool_rows(3))}, {})
    with pytest.raises(ValueError, match="general_ratio"):
        MC.mix_corpus("tool.jsonl", "out.jsonl", [], general_ratio=ratio)
    assert fs.writes == {}
    assert written == {}
