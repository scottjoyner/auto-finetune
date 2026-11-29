"""Characterization of the *current* xwing admission path after latch retirement.

Operator sign-off (2026-11-25) retired the independent recovery latch from
``training_admission.read_live()``. These tests pin what that live path does
today, end to end: the stop file still blocks unconditionally, and with no stop
file admission is decided only by memory headroom, PSI memory pressure and the
model inventory. Failures to read/parse telemetry fail closed as
``telemetry_unavailable``. The retired latch must not be consulted in any case.

These are deliberate current-behavior tests, not a policy proposal: if the
gates change, this file should be updated alongside an explicit policy change.
"""
from types import SimpleNamespace

import pytest

from src import training_admission as a

EMBEDDING_ONLY = [{"type": "embedding", "loaded_instances": [{"id": "embed"}]}]
LLM_RESIDENT = EMBEDDING_ONLY + [{"type": "llm", "loaded_instances": [{"id": "ornith"}]}]


@pytest.fixture
def live(monkeypatch, tmp_path):
    """A healthy xwing host: no stop file, retired latch absent, good telemetry."""
    monkeypatch.setattr(a.socket, "gethostname", lambda: "xwing")
    stop = tmp_path / "launch-next.stop"
    latch = tmp_path / "private" / "hold"  # deliberately absent
    meminfo = tmp_path / "meminfo"
    pressure = tmp_path / "pressure"
    monkeypatch.setattr(a, "STOP", stop)
    monkeypatch.setattr(a, "RECOVERY_LATCH", latch)
    monkeypatch.setattr(a, "MEMINFO", meminfo)
    monkeypatch.setattr(a, "PRESSURE", pressure)
    monkeypatch.setattr(a, "read_model_inventory", lambda: list(EMBEDDING_ONLY))

    def retired_latch_must_not_be_consulted():
        raise AssertionError("retired recovery latch was consulted")

    monkeypatch.setattr(a, "_independent_recovery_latch", retired_latch_must_not_be_consulted)

    def set_mem(kib):
        meminfo.write_text(f"MemTotal: 100000000 kB\nMemAvailable: {kib} kB\n")

    def set_psi(some="0.00", full="0.00"):
        pressure.write_text(
            f"some avg10={some} avg60=0.00 avg300=0.00 total=1\n"
            f"full avg10={full} avg60=0.00 avg300=0.00 total=0\n"
        )

    set_mem(a.MIN_KIB + 1024)
    set_psi()

    def set_inventory(models):
        monkeypatch.setattr(a, "read_model_inventory", lambda: list(models))

    return SimpleNamespace(
        stop=stop, latch=latch, meminfo=meminfo, pressure=pressure,
        set_mem=set_mem, set_psi=set_psi, set_inventory=set_inventory,
    )


def test_healthy_telemetry_admitted_with_retired_latch_absent(live):
    assert a.read_live() == a.Decision(True, "admitted")


def test_present_well_formed_latch_no_longer_gates(live):
    # Under the pre-retirement policy this exact state returned "recovery_latch".
    live.latch.parent.mkdir(mode=0o700)
    live.latch.write_text("hold")
    live.latch.chmod(0o600)
    assert a.read_live() == a.Decision(True, "admitted")


def test_stop_file_still_blocks_ahead_of_all_other_gates(live):
    live.set_mem(-1)  # every other gate would deny too
    live.set_psi(some="9.9", full="9.9")
    live.set_inventory([])
    live.stop.write_text("STOP")
    assert a.read_live() == a.Decision(False, "stop_file")


@pytest.mark.parametrize("kib", [-1, 0, 1024, a.MIN_KIB - 1])
def test_memory_headroom_gate_denies(live, kib):
    live.set_mem(kib)
    assert a.read_live() == a.Decision(False, "insufficient_memory")


def test_missing_memavailable_line_is_insufficient_memory(live):
    live.meminfo.write_text("MemTotal: 100000000 kB\n")
    assert a.read_live() == a.Decision(False, "insufficient_memory")


def test_minimum_headroom_boundary_is_admitted(live):
    live.set_mem(a.MIN_KIB)
    assert a.read_live() == a.Decision(True, "admitted")


@pytest.mark.parametrize("kwargs", [
    {"some": "3.1"}, {"full": "1.1"}, {"some": "-0.1"},
])
def test_psi_gate_denies(live, kwargs):
    live.set_psi(**kwargs)
    assert a.read_live() == a.Decision(False, "memory_pressure")


def test_psi_boundary_is_admitted(live):
    live.set_psi(some="3.0", full="1.0")
    assert a.read_live() == a.Decision(True, "admitted")


def test_resident_llm_still_denies(live):
    live.set_inventory(LLM_RESIDENT)
    assert a.read_live() == a.Decision(False, "resident_inference")


def test_unusable_inventory_is_a_distinct_denial(live):
    live.set_inventory([])
    assert a.read_live() == a.Decision(False, "model_inventory_unavailable")


@pytest.mark.parametrize("remove", ["meminfo", "pressure"])
def test_missing_telemetry_file_fails_closed(live, remove):
    getattr(live, remove).unlink()
    assert a.read_live() == a.Decision(False, "telemetry_unavailable")


def test_inventory_read_failure_fails_closed(live, monkeypatch):
    def explode():
        raise ValueError("inventory status")
    monkeypatch.setattr(a, "read_model_inventory", explode)
    assert a.read_live() == a.Decision(False, "telemetry_unavailable")


@pytest.mark.parametrize("pressure_text", [
    "some avg60=0.00 total=1\nfull avg10=0.00 total=0\n",  # missing avg10
    "some avg10=oops avg60=0.00 total=1\nfull avg10=0.00 total=0\n",  # not a float
])
def test_malformed_pressure_fails_closed(live, pressure_text):
    live.pressure.write_text(pressure_text)
    assert a.read_live() == a.Decision(False, "telemetry_unavailable")


def test_other_host_bypasses_all_gates_and_the_retired_latch(live, monkeypatch):
    monkeypatch.setattr(a.socket, "gethostname", lambda: "x1-370.example.net")
    live.meminfo.unlink()
    live.pressure.unlink()
    assert a.read_live() == a.Decision(True, "other_host")
