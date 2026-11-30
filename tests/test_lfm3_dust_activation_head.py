"""No-model tests for activation-conditioned forward-only LFM3 prediction."""
import pytest

from src.lfm3_dust_activation_head import (
    ActivationDirectionHead, _context,
)
from src.lfm3_dust_predictive_probe import validate

D = (1., 0., 0., 0., 0., 0., 0., 0.)
NEG = (-1., 0., 0., 0., 0., 0., 0., 0.)
C1 = (1., 0., 0., 0.)
C2 = (0., 1., 0., 0.)


def test_head_conditioning_shifts_predictions_from_same_direction():
    head = ActivationDirectionHead()
    head.observe(D, C1, 0.5, episode=0, measured=True)
    head.observe(D, C2, -0.5, episode=0, measured=True)
    assert head.predict(D, C1, episode=0)["evidence"] == 0
    good = head.predict(D, C1, episode=1)
    bad = head.predict(D, C2, episode=1)
    assert good["predicted_gain"] > bad["predicted_gain"]
    assert good["evidence"] == bad["evidence"] == 2
    assert good["head_disagreement"] >= 0


def test_prompt_context_is_required_and_strict():
    assert _context((3., 0., 4., 0.)) == (0.6, 0., 0.8, 0.)
    for bad in ((0.,0.,0.,0.), (float("nan"),0.,0.,1.),
                (float("inf"),0.,0.,1.), (True,0.,0.,1.),
                (1.,0.,0.), ("private text",0.,0.,1.)):
        with pytest.raises(ValueError):
            _context(bad)


def test_head_refuses_test_labels_and_unprobed_outcomes():
    head = ActivationDirectionHead()
    for split in ("selection", "untouched_test", "private", "validation"):
        with pytest.raises(ValueError):
            head.observe(D, C1, 0.01, episode=0, split=split, measured=True)
    with pytest.raises(ValueError):
        head.observe(D, C1, 0.02, episode=0, measured=False)
    assert head.size == 0


def test_cross_episode_no_future_info():
    head = ActivationDirectionHead(capacity=2)
    assert head.rank([NEG, D], C1, episode=0) == [0, 1]
    head.observe(D, C1, 1, episode=0, measured=True)
    head.observe(NEG, C1, -1, episode=0, measured=True)
    assert head.rank([NEG, D], C1, episode=1) == [1, 0]
    head.observe(D, C1, .3, episode=1, measured=True)
    assert head.size == 2
    with pytest.raises(ValueError):
        head.observe(D, C1, .5, episode=0, measured=True)


def test_optin_new_policy_remains_bounded():
    validate(seed=1, steps=3, draws=2, policy="activation_attended")
    with pytest.raises(ValueError):
        validate(seed=1, steps=10, draws=2, policy="activation_attended")


def test_cold_start_no_data_zero_is_distinct_from_evidence_backed_zero():
    """A zero predicted_gain is not, by itself, an abstention signal.

    With no visible train probes the head must abstain: `predicted_gain == 0.0`
    is uninformative and is flagged (`evidence == 0`, `status == cold_start`).
    Injected symmetric train-only probes can also make the attention-weighted
    estimate land on exactly 0.0, but that zero is evidence-backed and must
    carry a different status. Conflating the two would let an uninformative
    predictor masquerade as a calibrated zero. No model or forward pass is
    involved; all data below is injected in-memory.
    """
    head = ActivationDirectionHead()
    cold = head.predict(D, C1, episode=0)
    assert cold["predicted_gain"] == 0.0
    assert cold["evidence"] == 0
    assert cold["head_disagreement"] == 0.0
    assert cold["status"] == "cold_start"

    # Inject two measured train probes with cancelling gains. Identical
    # direction/context and equal logits give equal attention weights, so both
    # heads return the plain mean (+0.5 + -0.5) / 2 == 0.0.
    head.observe(D, C1, +0.5, episode=0, measured=True)
    head.observe(D, C1, -0.5, episode=0, measured=True)
    zero = head.predict(D, C1, episode=1)
    assert zero["predicted_gain"] == pytest.approx(0.0)
    assert zero["evidence"] == 2
    assert zero["status"] == "prior_train_probe_two_head_attention"
    # Same numeric prediction, different epistemic meaning: must be distinct.
    assert cold["status"] != zero["status"]
    assert cold["evidence"] != zero["evidence"]
