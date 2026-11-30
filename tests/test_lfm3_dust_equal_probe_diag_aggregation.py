"""Hermetic unit tests for the pure equal-probe diagnostic summary validator.

_diag() is the pure arithmetic gate that recomputes the published
mean_completion_loss from the two fixed diagnostic partitions (4 same-family
and 2 transfer samples) and checks the weighted aggregate within tolerance.
It does no I/O and loads no model, so these are fully offline checks.
"""
import pytest

from src.lfm3_dust_equal_probe_review import _diag


def _row(count, mean):
    return {"count": count, "mean_completion_loss": mean}


def _report(mean, same=.5, transfer=.8, forwards=6):
    return {
        "mean_completion_loss": mean,
        "by_family": {
            "diagnostic_same_family": _row(4, same),
            "diagnostic_transfer": _row(2, transfer),
        },
        "diagnostic_model_forwards": forwards,
    }


# For same=.5 and transfer=.8 the mandated 4:2 weighting gives exactly .6.
WEIGHTED = (4 * .5 + 2 * .8) / 6


def test_weighted_partition_mean_is_recomputed_and_accepted():
    assert _diag(_report(WEIGHTED)) is True


def test_unweighted_or_misweighted_aggregate_is_rejected():
    # Plain mean of the two partitions (.65) ignores the 4:2 sample split.
    assert _diag(_report((.5 + .8) / 2)) is False
    # Reversing the weights (.55) is equally invalid.
    assert _diag(_report((2 * .5 + 4 * .8) / 6)) is False


def test_aggregate_must_match_within_close_tolerance():
    assert _diag(_report(WEIGHTED + 1e-9)) is True   # inside the 1e-8 tolerance
    assert _diag(_report(WEIGHTED + 1e-3)) is False  # clearly outside it
    assert _diag(_report(WEIGHTED - 1e-3)) is False


def test_diagnostic_structure_and_counts_are_validated():
    assert _diag({}) is False
    bad = _report(WEIGHTED)
    bad["diagnostic_model_forwards"] = 5
    assert _diag(bad) is False
    bad = _report(WEIGHTED)
    bad["by_family"]["diagnostic_same_family"]["count"] = 2
    assert _diag(bad) is False
    bad = _report(WEIGHTED)
    del bad["by_family"]["diagnostic_transfer"]
    assert _diag(bad) is False
    bad = _report(WEIGHTED)
    bad["by_family"]["diagnostic_transfer"]["mean_completion_loss"] = float("nan")
    assert _diag(bad) is False
    bad = _report(WEIGHTED)
    bad["by_family"]["diagnostic_transfer"]["mean_completion_loss"] = 101.
    assert _diag(bad) is False
