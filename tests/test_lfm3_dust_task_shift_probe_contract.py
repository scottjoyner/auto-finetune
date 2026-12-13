"""Fixture-independent contracts recovered from historical research tests."""
import pytest
from src.lfm3_dust_task_shift_probe import NEW_SEEDS, curriculum, directions, task_hash


def test_new_novel_task_seeds_and_prompts_are_strictly_unique():
    keys=[]
    for seed in NEW_SEEDS:
        rows=curriculum(seed)
        assert len(rows)==6
        assert all(x["family"]=="sort_two_words" for x in rows)
        keys.extend(r["input_key"] for r in rows)
        assert all("Sort these two lowercase words" in x["prompt"] for x in rows)
        assert len({task_hash(x) for x in rows})==6
        for ep in range(6):
            d=directions(seed,ep)
            assert len(d)==8
            for i in range(0,8,2):
                assert d[i][0]==d[i+1][0]
                assert d[i][1]==1 and d[i+1][1]==-1
                assert all(a==-b for a,b in zip(d[i][2],d[i+1][2]))
    assert len(set(keys))==18
    with pytest.raises(ValueError):
        curriculum(16)
