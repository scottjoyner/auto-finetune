"""Hermetic unit tests for the pure eval.criteria helpers (no GPU/network/model).

Criteria.score normalizes a weighted metric sum; Criteria.validate compares
option values against inclusive constraint thresholds. Both are pure and
offline, so they can be pinned without any inference or fleet resources.
"""

from eval.criteria import CRITERIA_KV_CACHE, Criteria


def _close(a, b):
    return abs(a - b) < 1e-9


def test_score_is_weighted_normalized_sum():
    c = Criteria(name="t", dimensions={"a": 0.5, "b": 0.3, "c": 0.2})
    assert _close(c.score({"a": 1.0, "b": 0.5, "c": 0.0}), 0.65)
    assert _close(c.score({"a": 0.0, "b": 0.0, "c": 0.0}), 0.0)


def test_score_clamps_each_dimension_to_unit_interval():
    # a clamps down to 1.0 (5.0 input); b clamps up to 0.0 (-2.0 input);
    # missing c defaults to 0.0 -> 0.5*1 + 0.3*0 + 0.2*0 = 0.5.
    c = Criteria(name="t", dimensions={"a": 0.5, "b": 0.3, "c": 0.2})
    assert _close(c.score({"a": 5.0, "b": -2.0}), 0.5)


def test_score_missing_dimension_defaults_to_zero():
    c = Criteria(name="t", dimensions={"a": 0.6, "b": 0.4})
    assert _close(c.score({"a": 1.0}), 0.6)


def test_validate_uses_inclusive_constraint_bounds():
    c = Criteria(name="t", dimensions={}, constraints={"x": (0.0, 1.0)})
    assert c.validate({"x": 0.0}) is True
    assert c.validate({"x": 0.5}) is True
    assert c.validate({"x": 1.0}) is True
    assert c.validate({"x": 1.01}) is False
    assert c.validate({"x": -0.01}) is False


def test_validate_ignores_absent_keys_and_empty_constraints():
    c = Criteria(name="t", dimensions={}, constraints={"x": (0.0, 1.0)})
    assert c.validate({}) is True
    assert Criteria(name="none", dimensions={}).validate({"anything": 999}) is True


def test_real_template_bounds_and_normalization():
    assert CRITERIA_KV_CACHE.validate({"throughput": 1000.0}) is True
    assert CRITERIA_KV_CACHE.validate({"throughput": 1001.0}) is False
    assert CRITERIA_KV_CACHE.validate({"coherence": -0.1}) is False
    perfect = {k: 1.0 for k in CRITERIA_KV_CACHE.dimensions}
    assert _close(CRITERIA_KV_CACHE.score(perfect), 1.0)
