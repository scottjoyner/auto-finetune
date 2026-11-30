"""Hermetic tests for the `train` command dispatch in src.cli.

The real trainer scans datasets, imports transformers and loads a model onto a
GPU. Here ``src.train.main`` is replaced by a recorder, config loading and the
runtime lease/admission guards are stubbed, and every path comes from pytest's
``tmp_path`` (which lives under scratch TMPDIR when the suite is run there).
No GPU, network, operator files or real leases are touched.

Two entry points are covered:

* ``cli._dispatch`` -- pure flag parsing and trainer argument wiring, plus the
  user-facing error -> exit-code mapping.
* ``cli.main`` -- the admission/lease gate that wraps dispatch, including the
  dry-run exemption and the busy/admission-denied early returns.
"""
from __future__ import annotations

import contextlib

import pytest

import src.cli as cli
import src.locking as locking
import src.training_admission as admission
from src.config import Config
from src.train import TrainError


@pytest.fixture
def cfg(tmp_path):
    """A Config rooted entirely in tmp_path; no operator paths are consulted."""
    return Config(raw={
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "cleaned_dir": str(tmp_path / "cleaned"),
            "dataset_dir": str(tmp_path / "datasets"),
            "analysis_dir": str(tmp_path / "analysis"),
            "lock_dir": str(tmp_path / "locks"),
        },
        "train": {"model_name": "fake/model"},
    })


class FakeTrainer:
    """Stand-in for src.train.main: record args, return a chosen exit code."""

    def __init__(self, rc=0):
        self.rc = rc
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.rc


@pytest.fixture
def trainer(monkeypatch):
    fake = FakeTrainer()
    monkeypatch.setattr("src.train.main", fake)
    return fake


@pytest.fixture
def cli_env(monkeypatch, cfg):
    """Stub everything cli.main consults before it reaches _dispatch."""
    monkeypatch.setattr(cli, "load", lambda *a, **k: cfg)
    monkeypatch.setenv("AF_SKIP_UNMANAGED_CHECK", "1")
    monkeypatch.setattr(admission, "read_live",
                        lambda: admission.Decision(True, "hermetic_fixture"))
    monkeypatch.setattr(locking, "command_leases",
                        lambda *a, **k: contextlib.nullcontext())
    return cfg


def _only_call(trainer):
    assert len(trainer.calls) == 1, trainer.calls
    return trainer.calls[0]


# --------------------------------------------------------------------------- #
# _dispatch: flag parsing and argument wiring
# --------------------------------------------------------------------------- #
def test_train_dispatch_defaults(cfg, trainer):
    assert cli._dispatch(["cli", "train"], cfg=cfg) == 0
    assert _only_call(trainer) == (
        (cfg,),
        {"dry_run": False, "source": None, "label": None, "max_examples": None},
    )


def test_train_dispatch_parses_all_flags(cfg, trainer):
    argv = ["cli", "train", "--dry-run", "--source=hermes", "--label=ssd",
            "--max-examples=100"]
    assert cli._dispatch(argv, cfg=cfg) == 0
    assert _only_call(trainer) == (
        (cfg,),
        {"dry_run": True, "source": "hermes", "label": "ssd",
         "max_examples": 100},
    )


def test_train_dispatch_repeated_flags_keep_first_value(cfg, trainer):
    argv = ["cli", "train", "--source=hermes", "--source=opencode",
            "--label=first", "--label=second",
            "--max-examples=7", "--max-examples=9"]
    assert cli._dispatch(argv, cfg=cfg) == 0
    assert _only_call(trainer)[1] == {
        "dry_run": False, "source": "hermes", "label": "first",
        "max_examples": 7,
    }


@pytest.mark.parametrize("flag,expect", [
    ("--max-examples=abc", None),   # unparseable -> no cap, not a crash
    ("--max-examples=", None),
    ("--max-examples", None),       # bare flag is not a --name=value form
    ("--max-examples=-3", -3),      # ints are passed through verbatim
])
def test_train_dispatch_max_examples_parsing(cfg, trainer, flag, expect):
    assert cli._dispatch(["cli", "train", flag], cfg=cfg) == 0
    assert _only_call(trainer)[1]["max_examples"] == expect


def test_train_dispatch_ignores_lookalike_flags(cfg, trainer):
    argv = ["cli", "train", "--dry-run=0", "--source-path=/fake",
            "--labels=bad", "--max-examples2=5"]
    assert cli._dispatch(argv, cfg=cfg) == 0
    assert _only_call(trainer) == (
        (cfg,),
        {"dry_run": False, "source": None, "label": None, "max_examples": None},
    )


@pytest.mark.parametrize("rc", [0, 2, 17, 78])
def test_train_dispatch_propagates_trainer_exit_code(cfg, trainer, rc):
    trainer.rc = rc
    assert cli._dispatch(["cli", "train", "--dry-run"], cfg=cfg) == rc
    _only_call(trainer)  # no fallback run or swallowed failure


@pytest.mark.parametrize("error", [
    TrainError("no train.jsonl"),
    ValueError("bad train config"),
])
def test_train_dispatch_maps_user_errors_to_two(cfg, monkeypatch, capsys, error):
    def boom(*a, **k):
        raise error

    monkeypatch.setattr("src.train.main", boom)
    assert cli._dispatch(["cli", "train", "--dry-run"], cfg=cfg) == 2
    out = capsys.readouterr().out
    assert f"[error] {error}" in out


# --------------------------------------------------------------------------- #
# cli.main: admission and lease gate around the same dispatch
# --------------------------------------------------------------------------- #
def test_cli_main_train_passes_loaded_config_and_lease_context(
        cfg, trainer, cli_env, monkeypatch):
    seen = {}

    def fake_leases(config, cmd, label, runner=None):
        seen.update(config=config, cmd=cmd, label=label, runner=runner)
        return contextlib.nullcontext()

    monkeypatch.setattr(locking, "command_leases", fake_leases)
    rc = cli.main(["cli", "train", "--label=ssd", "--source=opencode",
                   "--max-examples=3"])
    assert rc == 0
    assert seen == {"config": cfg, "cmd": "train", "label": "ssd", "runner": None}
    assert _only_call(trainer) == (
        (cfg,),
        {"dry_run": False, "source": "opencode", "label": "ssd",
         "max_examples": 3},
    )


def test_cli_main_train_admission_hold_never_calls_trainer(
        cfg, trainer, cli_env, monkeypatch, capsys):
    monkeypatch.setattr(
        admission, "read_live",
        lambda: admission.Decision(False, "stop_file"))
    assert cli.main(["cli", "train", "--label=ssd"]) == 78
    assert trainer.calls == []
    assert "[train-admission] HOLD: stop_file" in capsys.readouterr().out


def test_cli_main_train_dry_run_skips_admission(cfg, trainer, cli_env, monkeypatch):
    checks = []

    def forbidden_read_live():
        checks.append("called")
        return admission.Decision(False, "stop_file")

    monkeypatch.setattr(admission, "read_live", forbidden_read_live)
    assert cli.main(["cli", "train", "--dry-run"]) == 0
    assert checks == []  # dry runs do not consume the admission gate
    assert _only_call(trainer)[1]["dry_run"] is True


def test_cli_main_train_busy_lease_returns_75(
        trainer, cli_env, monkeypatch, capsys):
    def busy(*a, **k):
        raise locking.ResourceBusy("gpu held by another job")

    monkeypatch.setattr(locking, "command_leases", busy)
    assert cli.main(["cli", "train"]) == 75
    assert trainer.calls == []
    assert "gpu held by another job" in capsys.readouterr().out


@pytest.mark.parametrize("rc", [2, 78])
def test_cli_main_train_propagates_trainer_exit_code(trainer, cli_env, rc):
    trainer.rc = rc
    assert cli.main(["cli", "train", "--label=ssd"]) == rc
    _only_call(trainer)
