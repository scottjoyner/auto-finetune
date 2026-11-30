"""Hermetic CLI tests for src.config_validator.main().

`load` is always replaced with a fake, so these tests never read config.yaml
(or any other real file) and never depend on the worktree name or cwd.
"""
from __future__ import annotations

import sys

import pytest

import src.config_validator as cv
from src.config import Config


VALID_CFG = Config(raw={
    "paths": {p: f"/data/{p}" for p in cv.REQUIRED_PATHS},
    "train": {"backend": "peft", "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
              "max_seq_length": 2048},
    "sources": {"opencode": {"db_path": ""}, "hermes": {"enabled": False}},
    "extract": {"min_messages": 2},
    "clean": {"max_chars_per_message": 4096},
    "format": {"template": "chatml"},
})

INVALID_CFG = Config(raw={
    "train": {"backend": "bogus", "max_seq_length": 0},
    "sources": {},
    "clean": {"max_chars_per_message": 4096},
    "format": {"template": "bogus"},
})


@pytest.fixture
def patch_load(monkeypatch):
    """Return a factory that patches cv.load to return a fixed Config.

    The returned list records the (args, kwargs) of every load() call so tests
    can assert main() asks for the default config with no arguments.
    """
    def _patch(cfg):
        calls = []

        def fake_load(*args, **kwargs):
            calls.append((args, kwargs))
            return cfg

        monkeypatch.setattr(cv, "load", fake_load)
        return calls

    return _patch


def test_main_valid_config_reports_valid(patch_load, capsys):
    calls = patch_load(VALID_CFG)
    assert cv.main([]) == 0
    out = capsys.readouterr().out
    assert "[config] Configuration valid" in out
    assert "issue(s) found" not in out
    assert calls == [((), {})]


def test_main_valid_config_strict_is_still_zero(patch_load, capsys):
    patch_load(VALID_CFG)
    assert cv.main(["--strict"]) == 0
    assert "[config] Configuration valid" in capsys.readouterr().out


def test_main_issues_are_reported_without_failing(patch_load, capsys):
    patch_load(INVALID_CFG)
    issues = cv.validate(INVALID_CFG)
    assert len(issues) == 5  # backend, model_name, max_seq, sources, template

    assert cv.main([]) == 0
    out = capsys.readouterr().out
    assert f"[config] {len(issues)} issue(s) found:" in out
    for issue in issues:
        assert f"  - {issue}" in out
    assert "Configuration valid" not in out


def test_main_strict_returns_one_on_issues(patch_load, capsys):
    patch_load(INVALID_CFG)
    assert cv.main(["--strict"]) == 1
    out = capsys.readouterr().out
    assert "[config] 5 issue(s) found:" in out
    assert "  - Missing train.model_name" in out


def test_main_with_no_argv_reads_sys_argv(patch_load, monkeypatch, capsys):
    patch_load(INVALID_CFG)
    monkeypatch.setattr(sys, "argv", ["config_validator", "--strict"])
    # argv=None must fall through to argparse's sys.argv parsing; the injected
    # --strict makes the same invalid config exit non-zero.
    assert cv.main() == 1
    assert "[config] 5 issue(s) found:" in capsys.readouterr().out


def test_main_unknown_flag_exits_two(patch_load):
    patch_load(VALID_CFG)
    with pytest.raises(SystemExit) as exc:
        cv.main(["--not-a-flag"])
    assert exc.value.code == 2
