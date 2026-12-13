"""Fixture-independent contracts recovered from historical research tests."""
import pytest
from src.lfm3_dust_online_one_feedback_trial import SEEDS, tasks, candidates, policy_choice


@pytest.mark.parametrize("seed",SEEDS)
def test_task_family_disjointness_and_equal_probes_from_new_seeds(seed):
    episodes=tasks(seed)
    assert [e["episode"] for e in episodes]==[12,13,14]
    keys=[x["input_key"] for row in episodes
          for label in ("training","diagnostic_same_family","diagnostic_transfer")
          for x in row[label]]
    assert len(keys)==21
    assert len(set(keys))==21
    for ep in (12,13,14):
        c=candidates(seed,ep)
        assert len(c)==8
        for i in range(0,8,2):
            assert c[i]["direction"]==[-v for v in c[i+1]["direction"]]
        assert policy_choice(seed,ep,[0.]*8,[0.]*8)==policy_choice(seed,ep,[0.]*8,[0.]*8)
    with pytest.raises(ValueError):
        candidates(seed,15)
