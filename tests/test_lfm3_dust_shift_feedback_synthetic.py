"""Synthetic-only contracts: no historical receipts or real model execution."""
import copy
import math
import pytest

from src.lfm3_dust_task_shift_gate import FrozenTaskShiftGate
from src.lfm3_dust_online_single_feedback import OnlineSingleFeedbackHead
from src.lfm3_dust_trainable_attention import ForwardOnlyNeuralAttentionHead
from src.lfm3_dust_text_family_curriculum import SEEDS, curriculum, manifest

D=(1.,0.,0.,0.,0.,0.,0.,0.)
C=(1.,0.,0.,0.)
NOVEL=(0.,1.,0.,0.)

def source(skill=True):
    rows=[]
    for ep in range(18):
        ctx=C if ep<12 else NOVEL
        rows.append({"phase":"train" if ep<12 else "transfer_evaluation",
                     "context":ctx,"signed_directions":[
                         {"predictions":{"neural":.02 if skill else 0.},
                          "measured_gain":.02} for _ in range(8)]})
    return {"seed":10,"head_parameters":195,"train_episodes":12,
            "transfer_family_feedback_used_for_training":False,
            "model_adapter_update_count":0,
            "head_frozen_before_transfer_sha256":"a"*64,
            "head_final_sha256":"a"*64,"events":rows}

def controller():
    head=ForwardOnlyNeuralAttentionHead(seed=10)
    for ep in range(12):
        head.tune_from_previous(episode=ep)
        head.observe_episode([(D,C,.02)]*8,episode=ep,measured=True)
    return OnlineSingleFeedbackHead(head,seed=28)

def test_gate_uses_train_only_and_never_grants_live_authority():
    r=source()
    gate=FrozenTaskShiftGate(source=r)
    assert gate.verified_skill
    assert gate.train_feedback_sample_count==80
    assert gate.calibration_sample_count==12
    assert gate.threshold==pytest.approx(.98)
    accepted=gate.evaluate(C,.01,candidate_index=0)
    assert accepted["guarded_head_prediction"]==.01
    rejected=gate.evaluate(NOVEL,.01,candidate_index=0)
    assert rejected["abstention_reason"]=="novel_activation_context"
    for result in (accepted,rejected):
        assert not result["model_update_permitted"]
        assert not result["weight_promotion_permitted"]
        assert not result["selected_for_live_probe"]
    altered=copy.deepcopy(r)
    altered["events"][12:]=[{"phase":"transfer_evaluation","context":C}]*6
    assert FrozenTaskShiftGate(source=altered).summary()==gate.summary()

def test_insufficient_skill_abstains():
    gate=FrozenTaskShiftGate(source=source(False))
    assert gate.evaluate(C,.01,candidate_index=0)["abstained"]

@pytest.mark.parametrize("ctx",[(0.,0.,0.,0.),(1.,0.,0.),(math.nan,0.,0.,0.)])
def test_invalid_context_rejected(ctx):
    with pytest.raises(ValueError):
        FrozenTaskShiftGate(source=source()).evaluate(ctx,0.,candidate_index=0)

def test_one_feedback_is_consumed_only_next_episode():
    ctrl=controller()
    sha=ctrl.head.parameter_sha256
    assert ctrl.prepare(episode=12)["previous_train_probes_consumed"]==0
    assert len(ctrl.forecast([D]*8,C,episode=12))==8
    assert ctrl.observe(D,C,.03,episode=12)["new_observations"]==1
    assert ctrl.head.parameter_sha256==sha
    result=ctrl.prepare(episode=13)
    assert result["previous_train_probes_consumed"]==1
    assert 1<=result["head_only_objective_forwards"]<=5
    assert 0<=result["head_only_accepted_updates"]<=2
    assert not result["model_weight_promotion_permitted"]
    assert result["model_adapter_updates"]==0
    assert ctrl.head.update_norm<=.6+1e-9

@pytest.mark.parametrize("bad",[math.nan,math.inf,100.001,-100.001])
def test_bad_feedback_leaves_no_pending_observation(bad):
    ctrl=controller()
    ctrl.prepare(episode=12)
    sha=ctrl.head.parameter_sha256
    with pytest.raises(ValueError):
        ctrl.observe(D,C,bad,episode=12)
    assert ctrl.pending is None and ctrl.last_observed==11
    assert ctrl.head.parameter_sha256==sha
    ctrl.observe(D,C,.01,episode=12)
    with pytest.raises(ValueError):
        ctrl.observe(D,C,.01,episode=12)

def test_feedback_rejects_out_of_order_episodes():
    ctrl=controller()
    with pytest.raises(ValueError):
        ctrl.prepare(episode=13)
    with pytest.raises(ValueError):
        ctrl.observe(D,C,.01,episode=12)
    ctrl.prepare(episode=12)
    with pytest.raises(ValueError):
        ctrl.prepare(episode=13)

def test_curriculum_is_disjoint_and_deterministic():
    keys=[]
    for seed in SEEDS:
        x=curriculum(seed)
        assert x==curriculum(seed)
        assert len(x["train"])==12 and len(x["transfer_evaluation"])==6
        assert {r["family"] for r in x["train"]}=={"first_word","last_word"}
        assert {r["family"] for r in x["transfer_evaluation"]}=={"uppercase"}
        assert len(manifest(seed)["train"])==64
        keys.extend(r["input_key"] for rows in x.values() for r in rows)
    assert len(set(keys))==54
