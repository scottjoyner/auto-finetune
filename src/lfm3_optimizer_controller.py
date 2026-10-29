"""Offline, fail-closed LFM3 optimizer proposal generator; never applies updates."""
import argparse
import json
import math
from pathlib import Path

SCHEMA = 'sensorgraft.lfm3.optimizer-proposal.v1'
MIN_HOLDOUT = 32
MIN_STEPS = 20
LIMITS = {'adamw': (1e-6, 2e-4), 'muon': (1e-5, 2e-3)}


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def propose(report):
    reasons = []
    if not isinstance(report, dict):
        return {'schema': SCHEMA, 'status': 'blocked', 'reasons': ['invalid_report'], 'proposal': None, 'weight_promotion_permitted': False}
    trials = report.get('optimizer_comparison')
    if not isinstance(trials, list) or not trials:
        return {'schema': SCHEMA, 'status': 'blocked', 'reasons': ['missing_trials'], 'proposal': None, 'weight_promotion_permitted': False}
    if report.get('synthetic_only') is not False:
        reasons.append('synthetic_or_unverified_dataset')
    if report.get('real_private_traces_used') is not True and not all(t.get('real_private_traces_used') is True for t in trials if isinstance(t, dict)):
        reasons.append('no_verified_real_trace_evaluation')
    if not isinstance(report.get('heldout_examples'), int) or report['heldout_examples'] < MIN_HOLDOUT:
        reasons.append('insufficient_holdout_examples')
    if not all(isinstance(t, dict) and t.get('real_private_traces_used') is True for t in trials):
        reasons.append('per_trial_trace_provenance_missing')
    candidates = []
    for t in trials:
        if not isinstance(t, dict):
            reasons.append('malformed_trial')
            continue
        name = t.get('optimizer')
        before, after = t.get('holdout_loss_before'), t.get('holdout_loss_after')
        if name not in LIMITS or not finite_number(before) or not finite_number(after) or before <= 0 or after < 0:
            reasons.append('invalid_optimizer_or_loss')
            continue
        if t.get('holdout_disjoint') is not True or t.get('model_backbone_weights_modified') is not False:
            reasons.append('holdout_or_backbone_integrity_failure')
            continue
        if not isinstance(t.get('steps'), int) or t['steps'] < MIN_STEPS:
            reasons.append('insufficient_training_steps')
        if after > before * 1.01:
            reasons.append('holdout_regression')
        lr = t.get('learning_rate')
        if not finite_number(lr) or not LIMITS[name][0] <= lr <= LIMITS[name][1]:
            reasons.append('missing_or_unsafe_learning_rate')
        digest = t.get('adapter_sha256')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            reasons.append('missing_or_invalid_adapter_digest')
        candidates.append((after / before, after, name, t))
    if not candidates:
        reasons.append('no_valid_trials')
    if reasons:
        return {'schema': SCHEMA, 'status': 'blocked', 'reasons': sorted(set(reasons)), 'proposal': None, 'weight_promotion_permitted': False}
    _, _, name, trial = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    lr = trial.get('learning_rate')
    if not finite_number(lr) or not LIMITS[name][0] <= lr <= LIMITS[name][1]:
        return {'schema': SCHEMA, 'status': 'blocked', 'reasons': ['missing_or_unsafe_learning_rate'], 'proposal': None, 'weight_promotion_permitted': False}
    # Only recommend a small next-step experiment, never change training or production state.
    proposed_lr = max(LIMITS[name][0], min(LIMITS[name][1], lr * 0.9))
    return {'schema': SCHEMA, 'status': 'review_required', 'reasons': ['independent_evaluation_and_human_approval_required'], 'proposal': {'optimizer': name, 'learning_rate': proposed_lr, 'source_adapter_sha256': trial.get('adapter_sha256')}, 'weight_promotion_permitted': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = propose(json.loads(args.report.read_text()))
    output = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end='')

if __name__ == '__main__':
    main()
