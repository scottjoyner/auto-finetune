import copy
from src.lfm3_optimizer_controller import propose


def report():
    return {'synthetic_only': False, 'real_private_traces_used': True, 'heldout_examples': 64, 'optimizer_comparison': [
        {'optimizer': 'adamw', 'holdout_loss_before': 1., 'holdout_loss_after': .8, 'holdout_disjoint': True, 'model_backbone_weights_modified': False, 'steps': 40, 'learning_rate': 0.0001},
        {'optimizer': 'muon', 'holdout_loss_before': 1., 'holdout_loss_after': .85, 'holdout_disjoint': True, 'model_backbone_weights_modified': False, 'steps': 40, 'learning_rate': 0.001}]}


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
