"""Fail-closed diagnostics for unreadable host/accelerator telemetry.

No GPU, network, SSH or model load: every probe is replaced with a synthetic
fake. Gate decisions and exit codes are pinned so this stays a wording/error-
handling change, not a policy change.
"""
from __future__ import annotations

import contextlib
import json
import sys
import types
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import fleet_training_placement as placement
from src import merge as M
from src import quantize as Q
from src import training_admission as A

GIB = 1024 * 1024
IDLE_INVENTORY = [{"type": "embedding", "loaded_instances": []}]


class _Response:
    status = 200

    def __init__(self, models):
        self._models = models

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, _size):
        return json.dumps({"models": self._models}).encode()


class _Opener:
    def __init__(self, models):
        self._models = models

    def open(self, _url, timeout=3):
        return _Response(self._models)


def _gone(*_args, **_kwargs):
    raise OSError("hostname unreachable at 127.0.0.1")


@pytest.fixture
def telemetry(monkeypatch, tmp_path):
    """Healthy synthetic xwing telemetry; hostname and inventory are patchable."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 32 GiB\nMemAvailable: {32 * GIB} kB\n")
    monkeypatch.setattr(A, "MEMINFO", meminfo)
    monkeypatch.setattr(A, "STOP", tmp_path / "launch-next.stop")
    monkeypatch.setattr(A.socket, "gethostname", lambda: "xwing")
    monkeypatch.setattr(A, "build_opener", lambda *a, **k: _Opener(IDLE_INVENTORY))
    return meminfo


@pytest.fixture
def forbid_model_load(monkeypatch):
    """Any torch/model import past preflight is an explicit test failure."""
    def forbidden(*_a, **_k):
        pytest.fail("model load started before preflight refusal")

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16, fake_torch.float16 = "bf16", "fp16"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    for name in ("peft", "transformers", "auto_gptq", "awq"):
        mod = types.ModuleType(name)
        mod.PeftModel = type("PeftModel", (), {"from_pretrained": staticmethod(forbidden)})
        mod.AutoModelForCausalLM = type("M", (), {"from_pretrained": staticmethod(forbidden)})
        mod.AutoTokenizer = type("T", (), {"from_pretrained": staticmethod(forbidden)})
        mod.AutoGPTQForCausalLM = type("Q", (), {"from_pretrained": staticmethod(forbidden)})
        mod.AutoAWQForCausalLM = type("AWQ", (), {"from_pretrained": staticmethod(forbidden)})
        monkeypatch.setitem(sys.modules, name, mod)


def _assert_actionable(text: str, action: str) -> None:
    assert "required " in text
    assert "available " in text
    assert f"before {action}" in text
    assert "restore the host or accelerator (GPU/NPU)" in text
    # No raw exception text or endpoint details leak into operator diagnostics.
    assert "127.0.0.1" not in text and "unreachable at" not in text


# --- training admission -----------------------------------------------------

def test_unreadable_hostname_fails_closed_with_diagnostic(telemetry, monkeypatch):
    monkeypatch.setattr(A.socket, "gethostname", _gone)
    result = A.read_live()
    assert result == A.Decision(False, "host_identity_unavailable")
    text = A.hold_text(result)
    assert "HOLD: host_identity_unavailable" in text
    _assert_actionable(text, "training")


@pytest.mark.parametrize("hostname", ["", "   ", None])
def test_blank_hostname_is_not_silently_treated_as_other_host(telemetry, monkeypatch, hostname):
    monkeypatch.setattr(A.socket, "gethostname", lambda: hostname)
    assert A.read_live() == A.Decision(False, "host_identity_unavailable")


def test_x1_370_still_follows_other_host_policy(telemetry, monkeypatch):
    """The vanished x1 node must not gain or lose an admission gate here."""
    monkeypatch.setattr(A.socket, "gethostname", lambda: "x1-370")
    assert A.read_live() == A.Decision(True, "other_host")


def test_unreadable_telemetry_reports_required_and_available(telemetry, monkeypatch):
    telemetry.unlink()
    result = A.read_live()
    assert result == A.Decision(False, "telemetry_unavailable")
    _assert_actionable(A.hold_text(result), "training")


def test_cli_train_hold_prints_diagnostic_before_config(telemetry, monkeypatch, capsys):
    from src import cli

    monkeypatch.setattr(A.socket, "gethostname", _gone)
    monkeypatch.setattr(cli, "load", lambda *a, **k: pytest.fail("config read before HOLD"))
    assert cli.main(["cli", "train"]) == 78
    out = capsys.readouterr().out
    assert "HOLD: host_identity_unavailable" in out
    _assert_actionable(out, "training")


def test_direct_train_hold_prints_diagnostic(telemetry, monkeypatch, capsys):
    from src import train

    monkeypatch.setattr(A.socket, "gethostname", _gone)
    assert train.main(cfg=None) == 78
    out = capsys.readouterr().out
    assert "HOLD: host_identity_unavailable" in out
    _assert_actionable(out, "training")


# --- merge / quantize preflight ---------------------------------------------

@pytest.mark.parametrize("hostname", ["gone", "   "])
def test_merge_preflight_refuses_unreadable_host(telemetry, monkeypatch, hostname):
    monkeypatch.setattr(A.socket, "gethostname", _gone if hostname == "gone"
                        else lambda: hostname)
    with pytest.raises(M.MergePreflightError) as caught:
        M.preflight_merge()
    assert "host identity unreadable" in str(caught.value)
    _assert_actionable(str(caught.value), "merging")


@pytest.mark.parametrize("hostname", ["gone", "   "])
def test_quantize_preflight_refuses_unreadable_host(telemetry, monkeypatch, hostname):
    monkeypatch.setattr(A.socket, "gethostname", _gone if hostname == "gone"
                        else lambda: hostname)
    with pytest.raises(Q.QuantizePreflightError) as caught:
        Q.preflight_quantize()
    assert "host identity unreadable" in str(caught.value)
    _assert_actionable(str(caught.value), "quantizing")


def test_merge_adapter_stops_before_output_dir(telemetry, monkeypatch, forbid_model_load,
                                               tmp_path):
    monkeypatch.setattr(A.socket, "gethostname", _gone)
    out = tmp_path / "merged"
    with pytest.raises(M.MergePreflightError):
        M.merge_adapter("adapter", "base", str(out))
    assert not out.exists()


def test_quantize_gptq_stops_before_output_dir(telemetry, monkeypatch, forbid_model_load,
                                               tmp_path):
    monkeypatch.setattr(A.socket, "gethostname", _gone)
    src = tmp_path / "merged"
    src.mkdir()
    out = tmp_path / "out"
    with pytest.raises(Q.QuantizePreflightError):
        Q.quantize_gptq(str(src), str(out))
    assert not out.exists()


def test_named_non_xwing_preflights_still_skip_inventory(telemetry, monkeypatch):
    """x1-370 keeps the memory-only preflight; no new accelerator gate."""
    def no_inventory(*_a, **_k):
        pytest.fail("inventory consulted on a non-xwing host")

    monkeypatch.setattr(A.socket, "gethostname", lambda: "x1-370")
    monkeypatch.setattr(A, "build_opener", no_inventory)
    assert M.preflight_merge() is None
    assert Q.preflight_quantize() is None


# --- x1 placement preflight --------------------------------------------------

def test_vanished_x1_host_has_actionable_no_go_diagnostic():
    status, reasons = placement.decide(None)
    assert (status, reasons) == ("NO_GO", ["remote_evidence_unavailable"])
    text = placement.diagnostic(status, reasons)
    assert "remote_evidence_unavailable: required reachable x1-370" in text
    assert "available unavailable" in text
    assert "restore the host and BatchMode SSH access" in text


def test_missing_r9700_has_actionable_no_go_diagnostic():
    evidence = {"host": "x1-370", "rocminfo_gfx1201": False, "pci_amd_displays": 1}
    status, reasons = placement.decide(evidence)
    assert status == "NO_GO" and "r9700_physical_gpu_missing" in reasons
    text = placement.diagnostic(status, reasons)
    assert "required original R9700 gfx1201" in text
    assert "available GPU/NPU absent or unreadable" in text
    assert "restore the OCuLink R9700" in text


def test_placement_cli_keeps_no_go_and_no_launch_authority():
    stream = StringIO()
    with patch.object(placement, "collect", return_value=None):
        with patch.object(sys, "argv", ["placement"]):
            with contextlib.redirect_stdout(stream):
                assert placement.main() == 78
    payload = json.loads(stream.getvalue())
    assert payload["status"] == "NO_GO"
    assert payload["may_launch_training"] is False
    assert "required reachable x1-370" in payload["diagnostic"]


def test_pass_has_no_no_go_diagnostic():
    evidence = {
        "host": "x1-370",
        "mem_available_kib": str(42 * GIB),
        "swap_free_kib": str(4 * GIB),
        "pressure": {"some": 0.0, "full": 0.0},
        "oculink_identity": {"root_port_present": True, "r9700_behind_root": True,
                             "switch_1478": True, "switch_1479": True},
        "rocminfo_gfx1201": True,
        "pci_amd_displays": 2,
        "lease": {"device": "gfx1201", "owner": "predictive-finetuning", "exclusive": True},
        "observer": {"ledger_verified": True, "last_observation_state": "healthy",
                     "age_seconds": 60},
        "data_free_bytes": 500 * 1024 ** 3,
    }
    status, reasons = placement.decide(evidence)
    assert (status, reasons) == ("PREFLIGHT_PASS", [])
    assert placement.diagnostic(status, reasons) == ""


# --- launch wrapper GPU probe ------------------------------------------------

def test_launch_next_gpu_probe_reports_required_available_remediation():
    source = (Path(__file__).resolve().parents[1] / "launch-next.sh").read_text()
    assert "GPU/NPU probe FAILED: required a visible accelerator" in source
    assert "available: ${GPU_PROBE_DETAIL:-unreadable}" in source
    assert "remediation: check 'rocm-smi'" in source
    # Explicitly diagnostic-only: the probe must not become a new gate.
    assert "Continuing (diagnostic-only probe; admission gate unchanged)" in source
    assert "if ! gpu_ok; then" in source
