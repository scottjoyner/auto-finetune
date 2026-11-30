"""Contracts for new task-family-disjoint LFM3 trainable Dust experiment."""
import math
import pytest
from src.lfm3_dust_text_family_curriculum import (
    SEEDS,TRAIN_EPISODES,TRANSFER_EPISODES,curriculum,manifest,_one,
)
from src.lfm3_dust_text_family_transfer_probe import validate,score_transfer,POLICIES
from src.lfm3_dust_trainable_attention import ForwardOnlyNeuralAttentionHead


def test_public_dataset_separate_families_and_no_reused_examples():
    ids=[]
    for s in SEEDS:
        data=curriculum(s)
        assert len(data["train"])==TRAIN_EPISODES==12
        assert len(data["transfer_evaluation"])==TRANSFER_EPISODES==6
        assert {x["family"] for x in data["train"]}=={"first_word","last_word"}
        assert {x["family"] for x in data["transfer_evaluation"]}=={"uppercase"}
        assert len({x["input_key"] for x in sum(data.values(),[])})==18
        for r in sum(data.values(),[]):
            assert r["answer"]!=r["foil"]
            assert all(ord(c)<128 for c in r["prompt"]+r["answer"])
        assert len(manifest(s)["train"])==64
        ids += [r["input_key"] for r in sum(data.values(),[])]
    # Across seeds: never reuse identical instruction+operand example.
    assert len(set(ids))==54


def test_only_preregistered_12_plus_6_trial_scope():
    for seed in SEEDS:
        validate(seed=seed)
        assert len(ForwardOnlyNeuralAttentionHead(seed=seed).params)==195
    for trial in (
        {"seed":9}, {"seed":13},{"seed":10,"train_episodes":13},
        {"seed":11,"transfer_episodes":5},
        {"seed":12,"signed_directions":4},
        {"seed":10,"sigma":0.1},
    ):
        with pytest.raises(ValueError):
            validate(**trial)


def test_transfer_score_exactly_six_episodes_and_all_signed_directions():
    events=[]
    for ep in range(12,18):
        rows=[{"measured_gain":float(i-3)/100,
               "predictions":{name:float(i-3)/100 if name=="neural" else 0.
                              for name in POLICIES}}
              for i in range(8)]
        events.append({"episode":ep,"phase":"transfer_evaluation","signed_directions":rows})
    stats=score_transfer(events)
    assert stats["neural"]["mean_squared_error"]==pytest.approx(0.)
    assert stats["neural"]["prospective_cases"]==48
    assert stats["zero"]["mean_squared_error"]>0.
    with pytest.raises(ValueError):
        score_transfer(events[:-1])
    with pytest.raises(ValueError):
        score_transfer(events[:1]+[{"episode":13,"phase":"transfer_evaluation",
                                    "signed_directions":events[1]["signed_directions"][:7]}]+events[2:])


def test_cold_neural_head_can_forecast_without_test_feedback():
    h=ForwardOnlyNeuralAttentionHead(seed=10)
    d=(1.,0.,0.,0.,0.,0.,0.,0.)
    c=(1.,0.,0.,0.)
    assert h.predict(d,c,episode=12)["historical_keys"]==0
    assert h.parameter_sha256==ForwardOnlyNeuralAttentionHead(seed=10).parameter_sha256


def test_injected_word_token_mapping_is_stable_and_fail_closed():
    """Hermetic contract for the frozen family mapping (no model runs).

    The extraction->uppercase transfer hinges on one encoding invariant: the
    same ordered (first,last) pair is routed across families under a shared
    identity suffix, every answer/foil is a single leading-space token, the
    uppercase target is derived from the FIRST (extraction) word, and an
    unregistered family fails closed.
    """
    for first,last in (("delta","ember"),("zephyr","acorn"),("marble","frost")):
        fw=_one("first_word",first,last)
        lw=_one("last_word",first,last)
        up=_one("uppercase",first,last)

        # Shared identity: only the family segment differs across the mapping.
        assert fw["input_key"]==f"first_word|{first}|{last}"
        assert lw["input_key"]==f"last_word|{first}|{last}"
        assert up["input_key"]==f"uppercase|{first}|{last}"
        assert len({r["input_key"].split("|",1)[1] for r in (fw,lw,up)})==1

        # Token boundary: one leading space, no other whitespace, one marker.
        for row in (fw,lw,up):
            assert row["prompt"].count("\nAnswer:")==1
            assert row["prompt"].endswith("\nAnswer:")
            for field in ("answer","foil"):
                tok=row[field]
                assert tok.startswith(" ") and not tok.startswith("  ")
                assert tok[1:] and tok[1:]==tok.strip()
                assert tok!=tok.strip()

        # Target/foil mapping across the family transfer.
        assert (fw["answer"],fw["foil"])==(" "+first," "+last)
        assert (lw["answer"],lw["foil"])==(" "+last," "+first)
        assert (up["answer"],up["foil"])==(" "+first.upper()," "+first)
        assert up["answer"]!=up["foil"]
        assert up["answer"]==fw["answer"].upper()

    with pytest.raises(ValueError,match="unknown_task_family"):
        _one("uppercase_last","delta","ember")
