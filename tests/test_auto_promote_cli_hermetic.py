"""Hermetic tests for the ``src.auto_promote`` CLI entrypoint (``main``).

Every collaborator is an in-memory double:

* ``load`` returns a sentinel object instead of reading a config file,
* ``AutoPromoter`` is replaced by a recorder, so no registry, feedback store,
  alert backend or JSON state file is ever constructed, and
* a ``builtins.open`` bomb fails the test on any accidental host IO.

The tests pin flag wiring, validation, output and branch precedence without a
GPU, network, wall clock or filesystem.
"""
from __future__ import annotations

import builtins
import json
from types import SimpleNamespace

import pytest

from src import auto_promote as AP

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class FakePromoter:
    """Records constructor config and method calls; returns canned results."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.calls = []
        self.register_result = "v-candidate"
        self.check_result = {"action": "promoted", "details": "score: 0.91"}
        self.status_result = {
            "active_ab_test": None,
            "last_promotion": 0,
            "last_rollback": 0,
        }

    def register_and_test(self, *args):
        self.calls.append(("register_and_test", args))
        return self.register_result

    def check_promotion(self):
        self.calls.append(("check_promotion", ()))
        return self.check_result

    def status(self):
        self.calls.append(("status", ()))
        return self.status_result


@pytest.fixture
def cli(monkeypatch):
    """Wire main() to doubles; expose the sentinel config and the call log."""
    cfg = object()  # deliberately not a Config: no code may inspect it
    loads = []
    built = []

    def fake_load(*args, **kwargs):
        loads.append((args, kwargs))
        return cfg

    def fake_promoter(cfg_arg):
        promoter = FakePromoter(cfg_arg)
        built.append(promoter)
        return promoter

    monkeypatch.setattr(AP, "load", fake_load)
    monkeypatch.setattr(AP, "AutoPromoter", fake_promoter)
    return SimpleNamespace(cfg=cfg, loads=loads, instances=built,
                           instance=lambda: built[-1])


@pytest.fixture
def no_host_io(monkeypatch):
    """Fail immediately if the CLI reaches a real file."""

    def forbidden_open(path, *args, **kwargs):
        raise AssertionError(f"unexpected real file IO: {path!r}")

    monkeypatch.setattr(builtins, "open", forbidden_open)


# --- no command / help ------------------------------------------------------

def test_no_args_prints_help_and_returns_zero(cli, capsys, no_host_io):
    assert AP.main([]) == 0
    out = capsys.readouterr().out
    assert "usage:" in out
    for flag in ("--register", "--label", "--checkpoint", "--base-model",
                 "--check", "--status"):
        assert flag in out
    assert cli.loads == [((), {})]
    assert len(cli.instances) == 1
    assert cli.instance().cfg is cli.cfg
    assert cli.instance().calls == []


def test_help_flag_exits_before_config_load(cli, capsys, no_host_io):
    with pytest.raises(SystemExit) as exc:
        AP.main(["--help"])
    assert exc.value.code == 0
    assert "--register" in capsys.readouterr().out
    assert cli.loads == []
    assert cli.instances == []


# --- registration validation ----------------------------------------------

@pytest.mark.parametrize("argv", [
    ["--register"],
    ["--register", "--label", "candidate"],
    ["--register", "--checkpoint", "/virtual/ckpt"],
    ["--register", "--label", "", "--checkpoint", "/virtual/ckpt"],
    ["--register", "--label", "candidate", "--checkpoint", ""],
])
def test_register_requires_label_and_checkpoint(argv, cli, capsys, no_host_io):
    assert AP.main(argv) == 1
    assert "[promote] --label and --checkpoint required" in capsys.readouterr().out
    assert cli.instance().calls == []


# --- registration dispatch -------------------------------------------------

def test_register_uses_default_base_model(cli, capsys, no_host_io):
    assert AP.main(["--register", "--label", "candidate",
                    "--checkpoint", "/virtual/ckpt"]) == 0
    assert cli.instance().calls == [
        ("register_and_test", ("candidate", "/virtual/ckpt", DEFAULT_BASE_MODEL)),
    ]
    assert capsys.readouterr().out == "[promote] Registered: v-candidate\n"


def test_register_forwards_explicit_base_model(cli, capsys, no_host_io):
    assert AP.main(["--register", "--label", "candidate",
                    "--checkpoint", "/virtual/ckpt",
                    "--base-model", "meta/custom-model"]) == 0
    assert cli.instance().calls == [
        ("register_and_test", ("candidate", "/virtual/ckpt", "meta/custom-model")),
    ]
    assert "Registered: v-candidate" in capsys.readouterr().out


def test_register_equals_form_flags_are_accepted(cli, capsys, no_host_io):
    assert AP.main(["--register", "--label=candidate",
                    "--checkpoint=/virtual/ckpt",
                    "--base-model=meta/custom-model"]) == 0
    assert cli.instance().calls == [
        ("register_and_test", ("candidate", "/virtual/ckpt", "meta/custom-model")),
    ]


def test_register_takes_precedence_over_check_and_status(cli, capsys, no_host_io):
    assert AP.main(["--register", "--label", "candidate",
                    "--checkpoint", "/virtual/ckpt", "--check", "--status"]) == 0
    assert cli.instance().calls == [
        ("register_and_test", ("candidate", "/virtual/ckpt", DEFAULT_BASE_MODEL)),
    ]


# --- check / status --------------------------------------------------------

def test_check_prints_action_and_details(cli, capsys, no_host_io):
    assert AP.main(["--check"]) == 0
    assert cli.instance().calls == [("check_promotion", ())]
    out = capsys.readouterr().out
    assert "[promote] Action: promoted\n" in out
    assert "[promote] Details: score: 0.91\n" in out
    assert "Registered:" not in out


def test_check_takes_precedence_over_status(cli, capsys, no_host_io):
    assert AP.main(["--check", "--status"]) == 0
    assert cli.instance().calls == [("check_promotion", ())]


def test_status_prints_json_snapshot(cli, capsys, no_host_io):
    assert AP.main(["--status"]) == 0
    assert cli.instance().calls == [("status", ())]
    assert json.loads(capsys.readouterr().out) == cli.instance().status_result


# --- argparse failures -----------------------------------------------------

@pytest.mark.parametrize("argv", [["--not-a-flag"], ["--base-model"]])
def test_bad_arguments_exit_two_without_touching_promoter(argv, cli, capsys,
                                                          no_host_io):
    with pytest.raises(SystemExit) as exc:
        AP.main(argv)
    assert exc.value.code == 2
    assert cli.loads == []
    assert cli.instances == []
