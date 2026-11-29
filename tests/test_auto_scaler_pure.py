"""Hermetic tests for the pure helpers in src.auto_scaler.

Every input here is in-memory arithmetic on floats/strings. ``recommend`` is
called with explicit VRAM numbers so it never reaches GPU/subprocess detection;
the auto-detect path itself is tested with ``detect_vram`` monkeypatched. No
filesystem, network, DB, clock, environment variable, subprocess, or
process-wide RNG is touched, so these tests are deterministic and safe to run
offline in any order.

``detect_vram`` (rocm-smi / nvidia-smi / torch) and ``main`` (stdout) are I/O
boundaries rather than pure helpers, so they are deliberately out of scope.
"""
from __future__ import annotations

from dataclasses import asdict

import pytest

from src import auto_scaler as AS


# --------------------------------------------------------------------------- #
# ScalingConfig -- plain mutable dataclass used as the recommendation contract
# --------------------------------------------------------------------------- #

def test_scaling_config_defaults():
    cfg = AS.ScalingConfig()
    assert cfg.max_seq_length == 64
    assert cfg.per_device_batch_size == 1
    assert cfg.gradient_accumulation_steps == 8
    assert cfg.load_in_4bit is False
    assert cfg.estimated_vram_gb == 0.0
    assert cfg.available_vram_gb == 0.0
    assert cfg.throughput_estimate == 0.0


def test_scaling_config_asdict_is_a_plain_detached_dict():
    cfg = AS.ScalingConfig()
    payload = asdict(cfg)
    assert type(payload) is dict
    assert set(payload) == {
        "max_seq_length", "per_device_batch_size", "gradient_accumulation_steps",
        "load_in_4bit", "estimated_vram_gb", "available_vram_gb",
        "throughput_estimate",
    }
    payload["max_seq_length"] = 999
    assert cfg.max_seq_length == 64  # mutating the dict cannot reach the dataclass


# --------------------------------------------------------------------------- #
# recommend -- hermeticity and VRAM pass-through
# --------------------------------------------------------------------------- #

def test_explicit_vram_never_calls_detect_vram(monkeypatch):
    def forbidden():
        raise AssertionError("detect_vram must not run when VRAM is supplied")

    monkeypatch.setattr(AS, "detect_vram", forbidden)
    cfg = AS.recommend(available_vram_gb=16.0, total_vram_gb=24.0)
    assert cfg.available_vram_gb == 16.0
    assert cfg.estimated_vram_gb == 24.0


@pytest.mark.parametrize("available,total", [
    (16.0, 16.0),
    (4.0, 48.0),
    (0.0, 15.0),
])
def test_recommend_mirrors_vram_inputs(available, total):
    cfg = AS.recommend(available_vram_gb=available, total_vram_gb=total)
    assert cfg.available_vram_gb == available
    assert cfg.estimated_vram_gb == total


def test_canonical_recommendation_is_fully_pinned():
    cfg = AS.recommend(
        available_vram_gb=16.0, total_vram_gb=16.0,
        model_params_b=0.5, prefer_quality=False, model_name="",
    )
    assert asdict(cfg) == {
        "max_seq_length": 128,
        "per_device_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "load_in_4bit": False,
        "estimated_vram_gb": 16.0,
        "available_vram_gb": 16.0,
        "throughput_estimate": 4.0,
    }


def test_recommend_is_deterministic_and_returns_independent_objects():
    kwargs = dict(available_vram_gb=8.0, total_vram_gb=16.0, model_params_b=0.5)
    first = AS.recommend(**kwargs)
    second = AS.recommend(**kwargs)
    assert first == second
    assert first is not second
    first.max_seq_length = 1
    assert second.max_seq_length != 1


@pytest.mark.parametrize("available,total,detected", [
    # Both omitted: both values come from detection.
    (None, None, (24.0, 19.0)),
    # Only one omitted: the supplied value wins for that side.
    (None, 32.0, (24.0, 19.0)),
    (10.0, None, (24.0, 19.0)),
])
def test_auto_detect_fills_only_missing_vram(monkeypatch, available, total, detected):
    calls = []

    def fake_detect():
        calls.append(True)
        return detected

    monkeypatch.setattr(AS, "detect_vram", fake_detect)
    cfg = AS.recommend(available_vram_gb=available, total_vram_gb=total)

    expected_available = detected[1] if available is None else available
    expected_total = detected[0] if total is None else total
    assert cfg.available_vram_gb == expected_available
    assert cfg.estimated_vram_gb == expected_total
    assert len(calls) == 1  # detected at most once even when both sides are missing


# --------------------------------------------------------------------------- #
# recommend -- free_for_data thresholds (model_params_b=0.5 -> free = VRAM - 4)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("available,expected_seq,expected_tput", [
    (16.0, 512, 1.0),  # free = 12  -> > 4
    (8.0, 256, 2.0),   # free = 4   -> boundary: > 2, not > 4
    (6.0, 128, 4.0),   # free = 2   -> boundary: > 1, not > 2
    (5.0, 64, 8.0),    # free = 1   -> boundary: else, not > 1
    (4.0, 64, 8.0),    # free = 0   -> else
    (2.0, 64, 8.0),    # free < 0   -> 30% fallback (0.6) -> else
])
def test_prefer_quality_sequence_ladder(available, expected_seq, expected_tput):
    cfg = AS.recommend(
        available_vram_gb=available, total_vram_gb=available,
        model_params_b=0.5, prefer_quality=True,
    )
    assert cfg.max_seq_length == expected_seq
    assert cfg.per_device_batch_size == 1
    assert cfg.gradient_accumulation_steps == 8  # quality path keeps the default
    assert cfg.throughput_estimate == expected_tput


@pytest.mark.parametrize("available,expected_seq,expected_batch,expected_accum,expected_tput", [
    (16.0, 128, 4, 2, 4.0),  # free = 12 -> > 4
    (8.0, 128, 2, 4, 4.0),   # free = 4  -> boundary: > 2
    (6.0, 64, 1, 8, 8.0),    # free = 2  -> boundary: > 1
    (5.0, 32, 1, 16, 16.0),  # free = 1  -> boundary: else
    (4.0, 32, 1, 16, 16.0),  # free = 0  -> else
    (2.0, 32, 1, 16, 16.0),  # free < 0  -> 30% fallback (0.6) -> else
])
def test_batch_preference_ladder(
    available, expected_seq, expected_batch, expected_accum, expected_tput,
):
    cfg = AS.recommend(
        available_vram_gb=available, total_vram_gb=available,
        model_params_b=0.5, prefer_quality=False,
    )
    assert cfg.max_seq_length == expected_seq
    assert cfg.per_device_batch_size == expected_batch
    assert cfg.gradient_accumulation_steps == expected_accum
    assert cfg.throughput_estimate == expected_tput


def test_low_vram_fallback_fraction_can_reach_the_top_rung():
    # model_params_b=10 -> model_mem=60, so free = 30-60-1 = -31 < 0.
    # The fallback is available * 0.3 = 9 GB, which is > 4 despite the
    # negative first estimate; this pins the fallback formula itself.
    kwargs = dict(available_vram_gb=30.0, total_vram_gb=48.0, model_params_b=10.0)
    batch_cfg = AS.recommend(**kwargs)
    quality_cfg = AS.recommend(**kwargs, prefer_quality=True)

    assert batch_cfg.max_seq_length == 128
    assert batch_cfg.per_device_batch_size == 4
    assert batch_cfg.throughput_estimate == 4.0
    assert quality_cfg.max_seq_length == 512
    assert quality_cfg.per_device_batch_size == 1
    assert quality_cfg.throughput_estimate == 1.0


# --------------------------------------------------------------------------- #
# recommend -- 4-bit gate and throughput relation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("model_params_b,available,expected_4bit", [
    (3.0, 40.0, False),   # model size exactly 3 -> not "> 3"
    (3.5, 64.0, True),    # large model even with ample VRAM
    (0.5, 8.0, False),    # VRAM exactly 8 -> not "< 8"
    (0.5, 7.9, True),     # low VRAM with a small model
    (10.0, 30.0, True),   # both triggers at once
])
def test_four_bit_gate_boundaries(model_params_b, available, expected_4bit):
    cfg = AS.recommend(
        available_vram_gb=available, total_vram_gb=64.0,
        model_params_b=model_params_b,
    )
    assert cfg.load_in_4bit is expected_4bit


@pytest.mark.parametrize("available,model_params_b,prefer_quality", [
    (16.0, 0.5, False),
    (8.0, 0.5, True),
    (6.0, 0.5, False),
    (5.0, 0.5, True),
    (30.0, 10.0, False),
])
def test_throughput_estimate_matches_declared_formula(
    available, model_params_b, prefer_quality,
):
    cfg = AS.recommend(
        available_vram_gb=available, total_vram_gb=available,
        model_params_b=model_params_b, prefer_quality=prefer_quality,
    )
    expected = (cfg.per_device_batch_size * cfg.gradient_accumulation_steps) / max(
        1, cfg.max_seq_length / 64,
    )
    assert cfg.throughput_estimate == expected


# --------------------------------------------------------------------------- #
# recommend -- LFM3-1.7B special case
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("model_name", [
    "LFM3-1.7B", "lfm3", "Lfm3-Turbo", "prefix-lfm3-suffix",
])
def test_lfm3_sub_2b_short_circuit(model_name):
    cfg = AS.recommend(
        available_vram_gb=1.0, total_vram_gb=15.0,
        model_params_b=1.7, model_name=model_name,
    )
    assert asdict(cfg) == {
        "max_seq_length": 4096,
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "load_in_4bit": False,  # short-circuit overrides the low-VRAM 4-bit gate
        "estimated_vram_gb": 15.0,
        "available_vram_gb": 1.0,
        "throughput_estimate": 2.0,
    }


def test_lfm3_short_circuit_ignores_prefer_quality():
    kwargs = dict(available_vram_gb=1.0, total_vram_gb=15.0,
                  model_params_b=1.7, model_name="LFM3")
    assert AS.recommend(**kwargs) == AS.recommend(**kwargs, prefer_quality=True)


def test_lfm3_case_does_not_apply_at_or_above_2b():
    cfg = AS.recommend(
        available_vram_gb=16.0, total_vram_gb=16.0,
        model_params_b=2.0, model_name="LFM3",
    )
    assert cfg.max_seq_length == 128  # ordinary ladder, not the 4096 shortcut
    assert cfg.per_device_batch_size == 2
    assert cfg.gradient_accumulation_steps == 4
    assert cfg.throughput_estimate == 4.0


@pytest.mark.parametrize("model_name", ["", "Qwen2.5-7B", "lfm-2"])
def test_lfm3_short_circuit_is_name_gated(model_name):
    cfg = AS.recommend(
        available_vram_gb=16.0, total_vram_gb=16.0,
        model_params_b=1.7, model_name=model_name,
    )
    assert cfg.max_seq_length == 128
    assert cfg.per_device_batch_size == 4
    assert cfg.gradient_accumulation_steps == 2
    assert cfg.throughput_estimate == 4.0
