import copy
from src.lfm3_optimizer_controller import propose


def report():
    return {'synthetic_only': False, 'real_private_traces_used': True, 'heldout_examples': 64, 'optimizer_comparison': [
        {'optimizer': 'adamw', 'holdout_loss_before': 1., 'holdout_loss_after': .8, 'holdout_disjoint': True, 'model_backbone_weights_modified': False, 'steps': 40, 'learning_rate': 0.0001, 'real_private_traces_used': True, 'adapter_sha256': 'a'*64},
        {'optimizer': 'muon', 'holdout_loss_before': 1., 'holdout_loss_after': .85, 'holdout_disjoint': True, 'model_backbone_weights_modified': False, 'steps': 40, 'learning_rate': 0.001, 'real_private_traces_used': True, 'adapter_sha256': 'b'*64}]}


def test_safe_trial_only_proposes():
    result = propose(report())
    assert result['status'] == 'review_required'
    assert result['proposal']['optimizer'] == 'adamw'
    assert result['weight_promotion_permitted'] is False


def test_synthetic_small_sample_blocked():
    r = report(); r.update(synthetic_only=True, heldout_examples=4)
    assert propose(r)['status'] == 'blocked'


def test_regression_blocks_all():
    r = report(); r['optimizer_comparison'][0]['holdout_loss_after'] = 1.2
    assert 'holdout_regression' in propose(r)['reasons']


def test_nan_cannot_win():
    r = report(); r['optimizer_comparison'][0]['holdout_loss_after'] = float('nan')
    assert propose(r)['status'] == 'blocked'


def test_no_backbone_changes():
    r = report(); r['optimizer_comparison'][0]['model_backbone_weights_modified'] = True
    assert propose(r)['status'] == 'blocked'


def test_missing_lr_blocks():
    r = report(); del r['optimizer_comparison'][0]['learning_rate']
    assert propose(r)['status'] == 'blocked'


def test_missing_provenance_blocks():
    r = report(); r['optimizer_comparison'][1]['real_private_traces_used'] = False
    assert 'per_trial_trace_provenance_missing' in propose(r)['reasons']


def test_invalid_digest_blocks():
    r = report(); r['optimizer_comparison'][1]['adapter_sha256'] = 'nope'
    assert 'missing_or_invalid_adapter_digest' in propose(r)['reasons']


def test_relative_improvement_wins():
    r = report(); r['optimizer_comparison'][0]['holdout_loss_before'] = .001
    r['optimizer_comparison'][0]['holdout_loss_after'] = .0009
    assert propose(r)['proposal']['optimizer'] == 'muon'


def test_invalid_report_blocks():
    assert propose([])['status'] == 'blocked'


def test_invalid_losing_candidate_lr_blocks():
    r = report(); r['optimizer_comparison'][1]['learning_rate'] = float('inf')
    assert 'missing_or_unsafe_learning_rate' in propose(r)['reasons']
