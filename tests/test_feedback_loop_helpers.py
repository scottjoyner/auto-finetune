"""Hermetic tests for the pure helpers in src/feedback_loop.py.

Collectors are built with ``object.__new__`` so ``__init__`` (and its ``_load()``
disk read) never runs. ``_detect_issues`` is pure; the state-only analysis
helpers are driven with in-memory stand-ins for ``atomic_write_json``, ``open``,
``os.makedirs`` and ``time.time``. Nothing here touches the project root, a
database, a model download or any external service.
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src import feedback_loop as FL
from src.feedback_loop import FeedbackCollector, FeedbackEntry, FeedbackSummary, main

# ---------------------------------------------------------------------------
# Fixtures / factories (no filesystem, config or clock access)
# ---------------------------------------------------------------------------

def _entry(eid="e1", session="s1", model="m1", inp="input", out="a fine output text",
           expected=None, score=0.9, ftype="auto", issues=None, ts=0.0, metadata=None):
    return FeedbackEntry(
        entry_id=eid,
        session_id=session,
        model_version=model,
        input_text=inp,
        output_text=out,
        expected_text=expected,
        score=score,
        feedback_type=ftype,
        issues=list(issues) if issues is not None else [],
        timestamp=ts,
        metadata=dict(metadata) if metadata is not None else {},
    )


def _collector(*entries, feedback_path="feedback.jsonl", summary_path="summary.json"):
    """A FeedbackCollector with no ``__init__`` -- no config or disk I/O."""
    collector = object.__new__(FeedbackCollector)
    collector.feedback_path = feedback_path
    collector.summary_path = summary_path
    collector.entries = list(entries)
    return collector


def _detect(entry):
    """Run the pure issue detector through an I/O-free collector."""
    return _collector()._detect_issues(entry)


class _Capture(io.StringIO):
    """StringIO that hands its final text to ``on_close`` when closed."""

    def __init__(self, on_close=None):
        super().__init__()
        self._on_close = on_close

    def close(self):
        if self._on_close is not None:
            self._on_close(self.getvalue())
        super().close()


class _MemIO:
    """In-memory stand-in for open()/os.makedirs()/os.path.exists()."""

    def __init__(self):
        self.files: dict[str, str] = {}
        self.writes: dict[str, str] = {}
        self.makedirs_calls: list[tuple[str, bool]] = []
        self.open_calls: list[tuple[str, str]] = []
        self.exists_override = None

    def exists(self, path):
        return str(path) in self.files if self.exists_override is None else self.exists_override

    def makedirs(self, path, exist_ok=False):
        self.makedirs_calls.append((str(path), exist_ok))

    def open(self, path, mode="r", *args, **kwargs):
        path = str(path)
        self.open_calls.append((path, mode))
        if "w" in mode:
            return _Capture(lambda text, p=path: self.writes.__setitem__(p, text))
        if "a" in mode:
            existing = self.writes.get(path, self.files.get(path, ""))
            return _Capture(
                lambda text, p=path, prefix=existing: self.writes.__setitem__(p, prefix + text))
        return io.StringIO(self.files[path])


@pytest.fixture
def mem_io(monkeypatch):
    """Install in-memory open/os; return the recorder for assertions."""
    recorder = _MemIO()
    fake_os = SimpleNamespace(
        path=SimpleNamespace(
            exists=recorder.exists,
            join=os.path.join,
            dirname=os.path.dirname,
        ),
        makedirs=recorder.makedirs,
    )
    monkeypatch.setattr(FL, "os", fake_os)
    monkeypatch.setattr(FL, "open", recorder.open, raising=False)
    return recorder


@pytest.fixture
def json_writes(monkeypatch):
    """Capture atomic_write_json calls instead of writing a real summary."""
    calls = []
    monkeypatch.setattr(FL, "atomic_write_json", lambda path, payload: calls.append((path, payload)))
    return calls


@pytest.fixture
def clock(monkeypatch):
    """Replace time.time with a fixed sequence (entry id, then timestamp)."""
    def _install(*values):
        ticks = iter(values)
        monkeypatch.setattr(FL, "time", SimpleNamespace(time=lambda: next(ticks)))
    return _install


# --- import surface --------------------------------------------------------

def test_public_surface():
    import src.feedback_loop as module

    assert module.FeedbackEntry is FeedbackEntry
    assert module.FeedbackSummary is FeedbackSummary
    assert module.FeedbackCollector is FeedbackCollector
    assert module.main is main


# --- dataclasses -----------------------------------------------------------

def test_feedback_entry_defaults_are_independent():
    first = FeedbackEntry(
        entry_id="a", session_id="s", model_version="m", input_text="i", output_text="o")
    second = FeedbackEntry(
        entry_id="b", session_id="s", model_version="m", input_text="i", output_text="o")

    assert first.expected_text is None
    assert first.score == 0.0
    assert first.feedback_type == "auto"
    assert first.issues == []
    assert first.timestamp == 0.0
    assert first.metadata == {}

    first.issues.append("leak")
    first.metadata["leak"] = True
    assert second.issues == []          # default_factory, not a shared list
    assert second.metadata == {}        # default_factory, not a shared dict


def test_feedback_entry_asdict_round_trip_is_json_safe():
    entry = _entry(expected="better", score=0.25, ftype="correction",
                   issues=["low_score"], ts=12.5, metadata={"code": 7})
    data = asdict(entry)

    assert data == {
        "entry_id": "e1", "session_id": "s1", "model_version": "m1",
        "input_text": "input", "output_text": "a fine output text",
        "expected_text": "better", "score": 0.25, "feedback_type": "correction",
        "issues": ["low_score"], "timestamp": 12.5, "metadata": {"code": 7},
    }
    assert FeedbackEntry(**data) == entry
    assert json.loads(json.dumps(data)) == data


def test_feedback_summary_defaults_are_independent():
    first = FeedbackSummary()
    second = FeedbackSummary()

    assert first.total_entries == 0
    assert first.avg_score == 0.0
    assert first.low_quality_count == 0
    assert first.issue_distribution == {}
    assert first.flagged_sessions == []
    assert first.repair_pairs == 0

    first.issue_distribution["x"] = 1
    first.flagged_sessions.append("s")
    assert second.issue_distribution == {}
    assert second.flagged_sessions == []


def test_feedback_summary_asdict_round_trip():
    summary = FeedbackSummary(
        total_entries=3, avg_score=0.5, low_quality_count=1,
        issue_distribution={"low_score": 1}, flagged_sessions=["s2"], repair_pairs=2)
    data = asdict(summary)

    assert data == {
        "total_entries": 3, "avg_score": 0.5, "low_quality_count": 1,
        "issue_distribution": {"low_score": 1}, "flagged_sessions": ["s2"],
        "repair_pairs": 2,
    }
    assert FeedbackSummary(**data) == summary


# --- _detect_issues --------------------------------------------------------

@pytest.mark.parametrize("score, flagged", [
    (0.0, True), (0.29, True), (0.3, False), (0.31, False), (1.0, False),
])
def test_low_score_threshold_is_strict(score, flagged):
    issues = _detect(_entry(score=score))
    assert ("low_score" in issues) is flagged


@pytest.mark.parametrize("output, expected", [
    ("", None),
    ("short", "too_short"),
    ("123456789", "too_short"),
    ("1234567890", None),        # exactly 10 chars
    ("x" * 5000, None),          # exactly 5000 chars
    ("x" * 5001, "too_long"),
])
def test_output_length_boundaries(output, expected):
    issues = _detect(_entry(out=output))
    assert ("too_short" in issues) is (expected == "too_short")
    assert ("too_long" in issues) is (expected == "too_long")


def test_repetition_requires_more_than_ten_words():
    ten_words = " ".join(["a"] * 10)
    eleven_words = " ".join(["a"] * 11)
    assert "repetitive" not in _detect(_entry(out=ten_words))
    assert "repetitive" in _detect(_entry(out=eleven_words))


def test_repetition_unique_ratio_boundary_is_strict():
    low_ratio = " ".join(["a", "b", "c", "d"] * 5)         # 4/20 = 0.2
    exact_ratio = " ".join(["a", "b", "c", "d", "e", "f"] + ["a"] * 14)  # 6/20 = 0.3
    assert "repetitive" in _detect(_entry(out=low_ratio))
    assert "repetitive" not in _detect(_entry(out=exact_ratio))


@pytest.mark.parametrize("output", [
    "error", "There was an Error", "EXCEPTION raised", "Traceback follows",
    "it failed", "CANNOT complete", "an error_in_output",
])
def test_error_patterns_are_case_insensitive(output):
    assert "error_in_output" in _detect(_entry(out=output))


def test_clean_output_has_no_detected_issues():
    assert _detect(_entry(out="a perfectly fine answer")) == []
    assert _detect(_entry(out="")) == []


def test_existing_issues_kept_first_and_detected_in_fixed_order():
    entry = _entry(score=0.1, out="error", issues=["custom"])
    assert _detect(entry) == [
        "custom", "low_score", "too_short", "error_in_output"]


def test_detect_issues_does_not_mutate_the_entry():
    original = ["custom"]
    entry = _entry(score=0.1, out="error", issues=original)
    detected = _detect(entry)

    assert detected is not original
    assert original == ["custom"]
    assert entry.issues == ["custom"]


# --- analyze / summary -----------------------------------------------------

def test_analyze_on_empty_store_is_a_noop(json_writes):
    summary = _collector().analyze()

    assert summary == FeedbackSummary()
    assert json_writes == []


def test_analyze_aggregates_scores_issues_flags_and_repairs(json_writes):
    entries = [
        _entry("e1", session="s1", score=1.0, out="fine output text"),
        _entry("e2", session="s2", score=0.0, out="error"),
        _entry("e3", session="s2", score=0.5, out="bad error output",
               expected="good output"),
        _entry("e4", session="s3", score=0.4, out="okay output text"),
    ]
    collector = _collector(*entries, summary_path="analysis/feedback-summary.json")

    summary = collector.analyze()

    assert summary.total_entries == 4
    assert summary.avg_score == pytest.approx(0.475)
    assert summary.issue_distribution == {
        "low_score": 1, "too_short": 1, "error_in_output": 2}
    assert summary.low_quality_count == 2
    assert sorted(summary.flagged_sessions) == ["s2", "s3"]
    assert summary.repair_pairs == 1
    # analyze recomputes detection and stores it back on each entry
    assert entries[1].issues == ["low_score", "too_short", "error_in_output"]
    assert entries[2].issues == ["error_in_output"]
    assert entries[0].issues == []
    # summary persistence goes through the injected writer, never the disk
    assert json_writes == [("analysis/feedback-summary.json", asdict(summary))]


def test_analyze_caps_flagged_sessions_at_100(json_writes):
    entries = [
        _entry(f"e{i}", session=f"s{i}", score=0.1) for i in range(150)]
    summary = _collector(*entries).analyze()

    assert summary.total_entries == 150
    assert summary.low_quality_count == 150
    assert len(summary.flagged_sessions) == 100
    assert set(summary.flagged_sessions) <= {f"s{i}" for i in range(150)}
    assert len(json_writes) == 1


def test_analyze_keeps_existing_issues_and_appends_detected(json_writes):
    entry = _entry(score=0.1, out="error", issues=["stale"])
    summary = _collector(entry).analyze()

    assert entry.issues == ["stale", "low_score", "too_short", "error_in_output"]
    assert summary.issue_distribution == {
        "stale": 1, "low_score": 1, "too_short": 1, "error_in_output": 1}


def test_summary_returns_the_written_dict(json_writes):
    collector = _collector(_entry(score=0.5))

    result = collector.summary()

    assert isinstance(result, dict)
    assert result["total_entries"] == 1
    assert len(json_writes) == 1
    assert json_writes[0][1] == result


# --- get_flagged_sessions --------------------------------------------------

def test_get_flagged_sessions_uses_score_or_detected_error(json_writes):
    e1 = _entry("e1", session="s1", score=0.2, out="clean output text")
    e2 = _entry("e2", session="s2", score=0.9, out="error happened here")
    e3 = _entry("e3", session="s3", score=0.9, out="fine output text")
    e4 = _entry("e4", session="s4", score=0.4, out="clean output text")
    collector = _collector(e1, e2, e3, e4, summary_path="summary.json")

    flagged = collector.get_flagged_sessions()

    # The implementation returns entries (not session ids), not just low-quality
    # ones: the 0.4 entry is below analyze()'s 0.5 cut but above the detector's.
    assert flagged == [e1, e2]
    assert all(f is collector.entries[i] for f, i in zip(flagged, [0, 1]))
    assert len(json_writes) == 1  # get_flagged_sessions runs analyze first


def test_get_flagged_sessions_keeps_duplicate_sessions(json_writes):
    e1 = _entry("e1", session="same", score=0.2)
    e2 = _entry("e2", session="same", score=0.1)

    assert _collector(e1, e2).get_flagged_sessions() == [e1, e2]


# --- generate_repair_pairs -------------------------------------------------

def test_generate_repair_pairs_filters_and_serializes(mem_io):
    keep = _entry("e1", inp="question 1", out="bad one", expected="good one",
                  issues=["low_score"], score=0.1)
    entries = [
        keep,
        _entry("e2", inp="question 2", out="same", expected="same"),
        _entry("e3", inp="question 3", out="bad", expected=None),
        _entry("e4", inp="question 4", out="bad", expected=""),
    ]
    collector = _collector(*entries)

    count = collector.generate_repair_pairs("some/dir/pairs.jsonl")

    assert count == 1
    text = mem_io.writes["some/dir/pairs.jsonl"]
    assert text.endswith("\n")
    assert [json.loads(line) for line in text.splitlines()] == [{
        "input": "question 1", "bad_output": "bad one", "good_output": "good one",
        "issues": ["low_score"], "score": 0.1,
    }]
    assert mem_io.makedirs_calls == [("some/dir", True)]


def test_generate_repair_pairs_bare_path_targets_current_dir(mem_io):
    collector = _collector(
        _entry("a", out="bad", expected="good 1"),
        _entry("b", out="worse", expected="good 2"),
    )

    assert collector.generate_repair_pairs("pairs.jsonl") == 2
    assert mem_io.makedirs_calls == [(".", True)]
    assert len(mem_io.writes["pairs.jsonl"].splitlines()) == 2


def test_generate_repair_pairs_empty_store_still_creates_file(mem_io):
    assert _collector().generate_repair_pairs("out/pairs.jsonl") == 0
    assert mem_io.writes["out/pairs.jsonl"] == ""
    assert mem_io.makedirs_calls == [("out", True)]


# --- record / persistence helpers -----------------------------------------

def test_init_builds_paths_from_cfg_without_io(monkeypatch):
    monkeypatch.setattr(FeedbackCollector, "_load", lambda self: None)
    cfg = SimpleNamespace(path=lambda name: os.path.join("/cfg", name))

    collector = FeedbackCollector(cfg)

    assert collector.cfg is cfg
    assert collector.feedback_path == "/cfg/analysis_dir/feedback.jsonl"
    assert collector.summary_path == "/cfg/analysis_dir/feedback-summary.json"
    assert collector.entries == []


def test_record_truncates_text_uses_clock_and_saves(clock, monkeypatch):
    clock(1000.5, 2000.25)
    collector = _collector()
    saved = []
    monkeypatch.setattr(collector, "_save_entry", saved.append)

    entry_id = collector.record(
        "s1", "m1", "i" * 2500, "o" * 2500, score=0.7, feedback_type="user",
        expected_text="e" * 2500, issues=["custom"], metadata={"k": 1})

    assert entry_id == "fb-1000500"
    assert len(saved) == 1
    assert collector.entries == saved
    entry = saved[0]
    assert entry is collector.entries[0]
    assert entry.timestamp == 2000.25
    assert entry.session_id == "s1" and entry.model_version == "m1"
    assert entry.input_text == "i" * 2000
    assert entry.output_text == "o" * 2000
    assert entry.expected_text == "e" * 2000
    assert entry.score == 0.7 and entry.feedback_type == "user"
    assert entry.issues == ["custom"] and entry.metadata == {"k": 1}


def test_record_defaults_and_empty_expected_text(clock, monkeypatch):
    clock(1.0, 2.0, 3.0, 4.0)
    collector = _collector()
    saved = []
    monkeypatch.setattr(collector, "_save_entry", saved.append)

    first_id = collector.record("s", "m", "in", "out", expected_text="")
    second_id = collector.record("s", "m", "in2", "out2")

    assert first_id == "fb-1000"
    assert second_id == "fb-3000"
    first, second = saved
    assert first.expected_text is None          # falsy -> None
    assert first.score == 0.0
    assert first.feedback_type == "auto"
    assert first.timestamp == 2.0
    assert second.timestamp == 4.0
    assert first.issues == [] and second.issues == []
    assert first.issues is not second.issues
    assert first.metadata == {} and second.metadata == {}
    assert first.metadata is not second.metadata


def test_save_entry_appends_one_json_line(mem_io):
    entry = _entry("a", metadata={"unicode": "café"})
    collector = _collector(feedback_path="dir/feedback.jsonl")

    collector._save_entry(entry)

    assert mem_io.makedirs_calls == [("dir", True)]
    assert mem_io.writes["dir/feedback.jsonl"] == json.dumps(asdict(entry)) + "\n"


def test_load_parses_entries_and_skips_blank_lines(mem_io):
    first = _entry("a", session="s1")
    second = _entry("b", session="s2")
    mem_io.files["feedback.jsonl"] = (
        "\n" + json.dumps(asdict(first)) + "\n  \n"
        + json.dumps(asdict(second)) + "\n")
    collector = _collector(feedback_path="feedback.jsonl")

    collector._load()

    assert collector.entries == [first, second]


def test_load_missing_file_is_a_noop(mem_io):
    mem_io.exists_override = False
    collector = _collector(feedback_path="missing.jsonl")

    collector._load()

    assert collector.entries == []
    assert mem_io.open_calls == []


def test_load_swallows_malformed_lines(mem_io):
    good = _entry("a")
    mem_io.files["feedback.jsonl"] = (
        json.dumps(asdict(good)) + "\nnot-json\n" + json.dumps(asdict(_entry("b"))) + "\n")
    collector = _collector(feedback_path="feedback.jsonl")

    collector._load()

    # The broad except aborts the whole loop, so only the first line survives.
    assert collector.entries == [good]


def test_load_swallows_unexpected_fields(mem_io):
    mem_io.files["feedback.jsonl"] = '{"entry_id": "only-one-field"}\n'
    collector = _collector(feedback_path="feedback.jsonl")

    collector._load()

    assert collector.entries == []


# --- CLI (stubbed collector, no config or disk) ----------------------------

@pytest.fixture
def cli(monkeypatch):
    """Install a stub collector + load(); return an events recorder."""
    def _install(summary=None, pairs=0, flagged=None):
        events = {}
        cfg = object()
        monkeypatch.setattr(FL, "load", lambda: cfg)

        class StubCollector:
            def __init__(self, real_cfg):
                events["cfg"] = real_cfg

            def analyze(self):
                return summary if summary is not None else FeedbackSummary()

            def generate_repair_pairs(self, path):
                events["pairs_path"] = path
                return pairs

            def get_flagged_sessions(self):
                return flagged or []

        monkeypatch.setattr(FL, "FeedbackCollector", StubCollector)
        return events
    return _install


def test_main_with_no_flags_prints_help(cli, capsys):
    events = cli()

    assert main([]) == 0
    assert events["cfg"] is not None
    assert "usage:" in capsys.readouterr().out


def test_main_runs_all_flags_with_stubbed_collector(cli, capsys):
    events = cli(
        summary=FeedbackSummary(
            total_entries=2, avg_score=0.5, low_quality_count=1,
            issue_distribution={"low_score": 1}, flagged_sessions=["s1"]),
        pairs=3,
        flagged=["s1", "s2"],
    )

    assert main(["--analyze", "--repair-pairs", "out/pairs.jsonl", "--flagged"]) == 0
    assert events["pairs_path"] == "out/pairs.jsonl"
    output = capsys.readouterr().out
    assert "[feedback] Total: 2, Avg score: 0.500" in output
    assert "[feedback] Low quality: 1" in output
    assert "[feedback] Issues: {'low_score': 1}" in output
    assert "[feedback] Flagged sessions: 1" in output
    assert "[feedback] Generated 3 repair pairs" in output
    assert "  s1\n  s2\n" in output


# --- hermeticity guard -----------------------------------------------------

def test_pure_helper_never_reaches_io_methods(monkeypatch, mem_io):
    def boom(*args, **kwargs):
        raise AssertionError("a pure helper reached an I/O method")

    monkeypatch.setattr(FeedbackCollector, "_load", boom)
    monkeypatch.setattr(FeedbackCollector, "_save_entry", boom)
    monkeypatch.setattr(FL, "atomic_write_json", boom)
    monkeypatch.setattr(FL, "open", boom, raising=False)

    assert _detect(_entry(score=0.0, out="error")) == [
        "low_score", "too_short", "error_in_output"]
