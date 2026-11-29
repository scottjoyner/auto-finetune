"""Fail-closed admission for xwing fine-tuning alongside inference.

This pre-start guard does not grant GPU leases or release security holds.
"""
from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from src.preflight_diagnostics import REMEDIATION, memory_text, telemetry_denial

STOP = Path("/media/scott/data/finetune-staging/launch-next.stop")
URL = "http://127.0.0.1:1234/api/v1/models"
MEMINFO = Path("/proc/meminfo")
PRESSURE = Path("/proc/pressure/memory")
MIN_KIB = 16 * 1024 * 1024

@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def read_mem_available_kib():
    """MemAvailable from /proc/meminfo in KiB, or None when absent."""
    mem = None
    for line in MEMINFO.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem = int(line.split()[1])
            break
    return mem


def read_model_inventory():
    """Read the local model inventory; shared by training and merge preflight."""
    opener = build_opener(ProxyHandler({}))
    with opener.open(URL, timeout=3) as response:
        if response.status != 200:
            raise ValueError("model inventory status")
        raw = response.read(1048577)
    if len(raw) > 1048576:
        raise ValueError("model inventory size")
    payload = json.loads(raw)
    return payload["models"] if isinstance(payload, dict) else None


def inventory_error(models):
    """Return a denial reason for unusable inventory, else None."""
    if not isinstance(models, list) or not models:
        return "model_inventory_unavailable"
    for model in models:
        if not isinstance(model, dict) or model.get("type") not in ("llm", "embedding"):
            return "model_inventory_invalid"
        if not isinstance(model.get("loaded_instances"), list):
            return "model_inventory_invalid"
    return None


def resident_llm(models):
    """True when an LLM is loaded for local inference (embedding is harmless)."""
    return any(m["type"] == "llm" and m.get("loaded_instances") for m in models)


def evaluate(host, stopped, available_kib, some, full, models):
    if host.lower().split(".")[0] != "xwing":
        return Decision(True, "other_host")
    if stopped:
        return Decision(False, "stop_file")
    if not isinstance(available_kib, int) or available_kib < MIN_KIB:
        return Decision(False, "insufficient_memory")
    if some is None or full is None or not (0 <= some <= 3.0 and 0 <= full <= 1.0):
        return Decision(False, "memory_pressure")
    problem = inventory_error(models)
    if problem:
        return Decision(False, problem)
    if resident_llm(models):
        return Decision(False, "resident_inference")
    return Decision(True, "admitted")


def host_identity():
    """Short local hostname, or None when identity cannot be read.

    A failed or blank lookup used to raise a traceback (train admission) or be
    silently treated as a non-xwing host (merge/quantize preflight). Neither is
    a trustworthy basis for host-specific placement, so callers fail closed on
    None. Named hosts, including x1-370, keep their existing policy.
    """
    try:
        raw = socket.gethostname()
    except (OSError, TypeError, ValueError):
        return None
    if not isinstance(raw, str):
        return None
    short = raw.strip().lower().split(".")[0]
    return short or None


def read_live():
    host = host_identity()
    if host is None:
        return Decision(False, "host_identity_unavailable")
    if host != "xwing":
        return Decision(True, "other_host")
    try:
        # Even a malformed/symlinked STOP means HOLD. The independent recovery
        # latch was retired by operator sign-off (2026-11-25); there is no
        # second private gate to consult and it must not be reintroduced here.
        try:
            STOP.lstat()
        except FileNotFoundError:
            pass
        else:
            return Decision(False, "stop_file")
        # Admission is governed by the stop-file and the memory/resident-
        # inference gates below. An approved recovery needs a separate policy
        # change, not rm -f.
        mem = read_mem_available_kib()
        psi = {}
        for line in PRESSURE.read_text().splitlines():
            fields = line.split()
            if fields and fields[0] in ("some", "full"):
                psi[fields[0]] = float(dict(x.split("=", 1) for x in fields[1:])["avg10"])
        models = read_model_inventory()
        return evaluate(host, False, mem, psi.get("some"), psi.get("full"), models)
    except (OSError, ValueError, TypeError, KeyError):
        return Decision(False, "telemetry_unavailable")


def diagnostic(result: Decision | str) -> str:
    """Explain a HOLD with required-vs-available and remediation.

    Wording only: the allow/deny decision and its reason code are unchanged, so
    callers that branch on `reason` keep exactly the same policy.
    """
    reason = result.reason if isinstance(result, Decision) else result
    if reason in ("host_identity_unavailable", "telemetry_unavailable"):
        return telemetry_denial(
            "training",
            "a reachable host with readable memory, pressure and model inventory",
        )
    if reason == "insufficient_memory":
        return (
            f"required floor {memory_text(MIN_KIB)}, available below floor; "
            f"{REMEDIATION} before training"
        )
    if reason == "memory_pressure":
        return (
            "required PSI some <= 3.0 and full <= 1.0, available above the gate; "
            f"{REMEDIATION} before training"
        )
    if reason == "stop_file":
        return (
            "required an active queue without the operator stop-file, "
            "available stop-file present; resolve the operator hold before training"
        )
    if reason in ("resident_inference", "model_inventory_unavailable",
                  "model_inventory_invalid"):
        return (
            "required an idle, readable local inference inventory, "
            "available resident LLM or unverifiable inventory; "
            "stop (unload) the resident LLM, restore the inventory endpoint, "
            "or use xwing placement before training"
        )
    return ""


def hold_text(result: Decision) -> str:
    """Stable [train-admission] HOLD line: reason code plus operator detail."""
    detail = diagnostic(result)
    return f"[train-admission] HOLD: {result.reason}" + (f"; {detail}" if detail else "")


def main():
    result = read_live()
    if result.allowed:
        print(f"[train-admission] PASS: {result.reason}", flush=True)
    else:
        print(hold_text(result), flush=True)
    return 0 if result.allowed else 78

if __name__ == "__main__":
    raise SystemExit(main())
