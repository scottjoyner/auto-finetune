"""Causal and fail-closed contracts for forward-only selective abstention."""
import math
import pytest

from src.lfm3_dust_uncertainty_gate import (
    CausalShrinkageGate,
    MIN_PRIOR_EPISODES,
    PROBES_PER_EPISODE,
)
from src.lfm3_dust_prequential_audit import validate, _metrics


def example_episode(prediction=.2,gain=.2):
    return [(prediction,gain)]*8


def test_only_previous_episodes_adjust_shrinkage():
    gate=CausalShrinkageGate()
    assert gate.predict(.2,episode=0)["predicted_gain"]==0
    assert gate.predict(.2,episode=0)["eligible_to_probe"] is False
    gate.observe_episode(example_episode(),episode=0,measured=True)
    alpha=gate.coefficient
    assert 0<alpha<1
    assert gate.predict(.2,episode=1)["predicted_gain"]==pytest.approx(alpha*.2)
    with pytest.raises(ValueError):
        gate.predict(.2,episode=0)


def test_abstain_on_sparse_and_misspecified_predictions():
    gate=CausalShrinkageGate()
    for ep in range(5):
        assert gate.predict(1.0,episode=ep)["eligible_to_probe"] is False
        gate.observe_episode(example_episode(1.0,-.1),episode=ep,measured=True)
    assert gate.coefficient==0
    assert gate.predict(1.,episode=5)["eligible_to_probe"] is False


def test_no_current_episode_training_labels():
    gate=CausalShrinkageGate()
    for kwargs in (
        {"episode":0,"split":"selection","measured":True},
        {"episode":0,"split":"untouched_test","measured":True},
        {"episode":0,"split":"train","measured":False},
        {"episode":1,"split":"train","measured":True},
    ):
        with pytest.raises(ValueError):
            gate.observe_episode(example_episode(),**kwargs)
    assert gate.size==gate.episodes==0
    with pytest.raises(ValueError):
        gate.observe_episode([(float("nan"),1.)]*8,episode=0,measured=True)


def test_variance_boundary_forces_abstain_without_promotion():
    """A positive point estimate that clears the skill gate is not enough:
    noisy history pushes the 2-sigma conservative lower bound to <= 0 and
    must force abstention. Neither abstention nor eligibility ever grants
    promotion authority. Hermetic: injected (prediction, gain) pairs only,
    no forwards, no model, no inference.
    """
    def tight_episode():
        return [(1.0, 1.0)] * PROBES_PER_EPISODE

    def noisy_episode():
        half = PROBES_PER_EPISODE // 2
        return ([(1.0, -1.0)] * half + [(1.0, 3.0)] * half)

    decisions = {}
    for name, make in (("tight", tight_episode), ("noisy", noisy_episode)):
        gate = CausalShrinkageGate()
        for episode in range(MIN_PRIOR_EPISODES):
            gate.observe_episode(make(), episode=episode, measured=True)
        decision = gate.predict(1.0, episode=MIN_PRIOR_EPISODES)
        decisions[name] = decision
        # Both histories clear skill with the same positive shrunken gain.
        assert decision["prior_training_episodes"] == MIN_PRIOR_EPISODES
        assert decision["historical_skill_gate"] is True
        assert decision["predicted_gain"] > 0

    assert decisions["tight"]["noise_rms"] < decisions["noisy"]["noise_rms"]
    assert decisions["tight"]["conservative_lower_bound"] > 0
    assert decisions["tight"]["eligible_to_probe"] is True
    # Same skill, same point estimate, but the larger noise penalty drives
    # the lower bound non-positive -> the gate must abstain.
    assert decisions["noisy"]["conservative_lower_bound"] <= 0
    assert decisions["noisy"]["eligible_to_probe"] is False
    # Fail closed: neither outcome grants optimizer or weight authority.
    for decision in decisions.values():
        assert decision["optimizer_switch_permitted"] is False
        assert decision["weight_update_permitted"] is False


def test_gate_future_decision_bounded_and_no_weight_authority():
    gate=CausalShrinkageGate()
    for ep in range(5):
        gate.observe_episode(example_episode(),episode=ep,measured=True)
    future=gate.predict(.2,episode=5)
    assert 0<=future["shrinkage_coefficient"]<=1
    assert future["prior_scalar_observations"]==40
    assert future["weight_update_permitted"] is False
    assert future["optimizer_switch_permitted"] is False
    assert isinstance(future["eligible_to_probe"],bool)


def test_original_and_preregistered_new_seed_bounds():
    for s in (1,2,3):
        validate(seed=s,episodes=8,candidates=4,sigma=.05)
    for s in (4,5,6):
        validate(seed=s,episodes=12,candidates=4,sigma=.05)
        with pytest.raises(ValueError):
            validate(seed=s,episodes=8,candidates=4,sigma=.05)
    with pytest.raises(ValueError):
        validate(seed=7,episodes=12,candidates=4,sigma=.05)


def test_legacy_metrics_and_new_cohort_horizon():
    rows=[{"episode":i,"candidates":[
        {"measured_gain":.1,"predictions":{x:0. for x in
            ("zero","historical_mean","direction","activation","calibrated")}}
        for _ in range(8)]} for i in range(12)]
    out=_metrics(rows,expected_episodes=12)
    assert out["zero"]["cases"]==88
    with pytest.raises(ValueError):
        _metrics(rows)
