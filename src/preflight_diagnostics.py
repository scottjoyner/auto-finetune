"""Shared wording for fail-closed merge/quantize preflight refusals.

Both preflights refuse before importing or loading a model. The denial text
reports only memory figures plus concrete next steps: no hostname, PIDs, model
identifiers, inventory payloads, URLs or raw exception messages. Keeping the
wording here stops merge and quantize diagnostics from drifting apart.
"""
from __future__ import annotations

KIB_PER_MIB = 1024
KIB_PER_GIB = 1024 * KIB_PER_MIB

REMEDIATION = "free memory, stop (unload) the resident LLM, or use xwing placement"


def memory_text(kib: int | None) -> str:
    """Render a KiB figure as GiB + MiB, or 'unreadable' when telemetry is absent."""
    if not isinstance(kib, int) or isinstance(kib, bool) or kib < 0:
        return "unreadable"
    return f"{kib // KIB_PER_GIB} GiB ({kib // KIB_PER_MIB} MiB)"


def denial(action: str, floor_kib: int, available_kib: int | None, reason: str) -> str:
    """Compose a refusal with the required floor, availability and remediation."""
    return (
        f"{reason}; required floor {memory_text(floor_kib)}, "
        f"available {memory_text(available_kib)}; "
        f"{REMEDIATION} before {action}"
    )
