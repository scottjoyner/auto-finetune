"""Always-runnable negative evidence contracts for recovered LFM3 reviewers."""
import importlib
import pytest

CASES = [('lfm3_dust_activation_review', 'review_activation', False), ('lfm3_dust_calibration_review', 'review', False), ('lfm3_dust_equal_probe_admission', 'assess', True), ('lfm3_dust_equal_probe_review', 'review', True), ('lfm3_dust_forward_review', 'verify', False), ('lfm3_dust_matched_gradient_review', 'verify', False), ('lfm3_dust_multiprompt_admission', 'assess', True), ('lfm3_dust_multiprompt_review', 'review', True), ('lfm3_dust_online_one_feedback_admission', 'assess', True), ('lfm3_dust_online_one_feedback_review', 'review', True), ('lfm3_dust_predictor_admission', 'assess', False), ('lfm3_dust_prequential_review', 'review', False), ('lfm3_dust_sandbox_update_admission', 'assess', True), ('lfm3_dust_sandbox_update_review', 'review', True), ('lfm3_dust_task_shift_admission', 'assess', True), ('lfm3_dust_task_shift_review', 'review', True), ('lfm3_dust_text_transfer_admission', 'assess', False), ('lfm3_dust_trainable_neural_admission', 'assess', False), ('lfm3_dust_trainable_neural_review', 'review', False), ('lfm3_dust_uncertainty_replay', 'replay', False), ('lfm3_dust_variance_admission', 'assess', True), ('lfm3_dust_variance_review', 'review', True), ('lfm3_real_lora_review', 'review', False), ('lfm3_dust_text_family_transfer_review', 'review', False)]

@pytest.mark.parametrize("module,function,root_required", CASES)
@pytest.mark.parametrize("payload", [None, {}, []])
def test_invalid_evidence_never_grants_authority(module,function,root_required,payload,tmp_path):
    fn=getattr(importlib.import_module("src."+module),function)
    result=fn(payload,repo_root=tmp_path) if root_required else fn(payload)
    assert result["status"]=="blocked"
    assert result["weight_promotion_permitted"] is False
    assert all(v is False for k,v in result.items() if k.endswith(("_permitted","_authorized","_qualified")))
