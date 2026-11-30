"""Hermetic tests for the src.data_quality CLI entry point (``main``).

Everything is confined to tmp_path + capsys/monkeypatch: no GPU, network,
database, or pre-existing data is touched.
"""
from __future__ import annotations

import json
import sys

import pytest

from src import data_quality as dq


def good_session(session_id: str, text: str = "hi") -> dict:
    """A well-formed raw (parts-shaped) session that scores ~0.95."""
    return {
        "session_id": session_id,
        "source": "opencode",
        "messages": [
            {"role": "user", "parts": [{"type": "text", "text": text}]},
            {"role": "assistant", "parts": [{"type": "text", "text": f"reply to {text}"}]},
        ],
    }


BAD_SESSION = {"session_id": "s-bad", "source": "opencode", "messages": []}


def write_jsonl(path, sessions=(), raw_lines=()) -> str:
    """Write JSON-encoded sessions plus optional non-JSON/blank raw lines."""
    path = str(path)
    with open(path, "w") as f:
        for session in sessions:
            f.write(json.dumps(session) + "\n")
        for line in raw_lines:
            f.write(line + "\n")
    return path


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_main_reports_totals_without_when_no_output(tmp_path, capsys):
    inp = write_jsonl(tmp_path / "in.jsonl", [
        good_session("s1", "alpha"),
        good_session("s2", "beta"),
        BAD_SESSION,
    ])

    assert dq.main(["--input", inp]) == 0

    out = capsys.readouterr().out
    assert "[quality] Total: 3, Passed: 2, Failed: 1" in out
    assert "[quality] Avg score:" in out
    assert "[quality] Issues:" in out  # the bad session produced issues
    assert not (tmp_path / "out.jsonl").exists()


def test_main_skips_malformed_and_blank_lines(tmp_path, capsys):
    inp = write_jsonl(
        tmp_path / "in.jsonl",
        sessions=[good_session("s1")],
        raw_lines=["", "not json at all", '{"broken": '],
    )

    assert dq.main(["--input", inp]) == 0
    out = capsys.readouterr().out
    assert "[quality] Total: 1, Passed: 1, Failed: 0" in out
    assert "[quality] Issues:" not in out


def test_main_output_creates_missing_parent_and_writes_passing_only(tmp_path, capsys):
    inp = write_jsonl(tmp_path / "in.jsonl", [good_session("s1"), BAD_SESSION])
    out_path = tmp_path / "nested" / "filtered.jsonl"

    assert dq.main(["--input", inp, "--output", str(out_path)]) == 0
    assert "Wrote 1 passing sessions to" in capsys.readouterr().out
    assert [s["session_id"] for s in read_jsonl(out_path)] == ["s1"]


@pytest.mark.parametrize("min_score, expected", [(0.5, 2), (0.99, 0)])
def test_main_min_score_controls_output(tmp_path, capsys, min_score, expected):
    inp = write_jsonl(tmp_path / "in.jsonl", [
        good_session("s1", "alpha"),
        good_session("s2", "beta"),
    ])
    out_path = tmp_path / f"out-{min_score}.jsonl"

    assert dq.main([
        "--input", inp,
        "--output", str(out_path),
        "--min-score", str(min_score),
    ]) == 0
    assert f"Wrote {expected} passing sessions to" in capsys.readouterr().out
    assert len(read_jsonl(out_path)) == expected


def test_main_report_flag_is_accepted(tmp_path, capsys):
    inp = write_jsonl(tmp_path / "in.jsonl", [good_session("s1")])

    assert dq.main(["--input", inp, "--report"]) == 0
    assert "[quality] Total: 1, Passed: 1, Failed: 0" in capsys.readouterr().out


def test_main_empty_input(tmp_path, capsys):
    inp = write_jsonl(tmp_path / "in.jsonl", raw_lines=["", "  "])

    assert dq.main(["--input", inp]) == 0
    out = capsys.readouterr().out
    assert "[quality] Total: 0, Passed: 0, Failed: 0" in out
    assert "[quality] Avg score: 0.000, Min: 0.000" in out
    assert "[quality] Issues:" not in out


def test_main_flags_duplicates_in_batch(tmp_path, capsys):
    duplicate = good_session("same")
    inp = write_jsonl(tmp_path / "in.jsonl", [duplicate, dict(duplicate)])

    assert dq.main(["--input", inp]) == 0
    out = capsys.readouterr().out
    assert "[quality] Total: 2, Passed: 2, Failed: 0" in out
    assert "'duplicate': 1" in out


def test_main_output_without_directory_component(tmp_path, monkeypatch, capsys):
    """The dirname fallback ('.') keeps bare filenames in the current dir."""
    monkeypatch.chdir(tmp_path)
    inp = write_jsonl(tmp_path / "in.jsonl", [good_session("s1")])

    assert dq.main(["--input", inp, "--output", "out.jsonl"]) == 0
    assert "Wrote 1 passing sessions to out.jsonl" in capsys.readouterr().out
    assert [s["session_id"] for s in read_jsonl(tmp_path / "out.jsonl")] == ["s1"]


def test_main_defaults_to_sys_argv(tmp_path, monkeypatch, capsys):
    inp = write_jsonl(tmp_path / "in.jsonl", [good_session("s1")])
    monkeypatch.setattr(sys, "argv", ["data_quality.py", "--input", inp])

    assert dq.main() == 0
    assert "[quality] Total: 1, Passed: 1, Failed: 0" in capsys.readouterr().out


def test_main_requires_input(capsys):
    with pytest.raises(SystemExit) as exc:
        dq.main([])
    assert exc.value.code == 2
    assert "--input" in capsys.readouterr().err


def test_main_rejects_invalid_min_score(tmp_path, capsys):
    inp = write_jsonl(tmp_path / "in.jsonl", [good_session("s1")])
    with pytest.raises(SystemExit) as exc:
        dq.main(["--input", inp, "--min-score", "not-a-number"])
    assert exc.value.code == 2
    assert "invalid float value" in capsys.readouterr().err


def test_main_missing_input_file_propagates(tmp_path):
    with pytest.raises(FileNotFoundError):
        dq.main(["--input", str(tmp_path / "does-not-exist.jsonl")])
