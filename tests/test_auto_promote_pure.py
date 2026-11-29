"""Hermetic, deterministic coverage for the testable surface of ``src.auto_promote``.

Nothing here touches a real registry, feedback store, alert backend, GPU,
network or wall clock:

* ``PromotionConfig`` is exercised as a plain dataclass,
* ``AutoPromoter`` is built with fake registry/feedback/alert collaborators and
  a config whose ``analysis_dir`` lives under ``tmp_path`` (state files are
  real JSON but confined to that temp directory), and
* the module's ``time`` reference is replaced with a frozen clock so the A/B
  duration gate and promotion timestamps are deterministic.

The branch logic is the focus: registration/AB fallback, metric recording,
sample-count and duration gates, winner/threshold/regression cutovers, state
persistence, status shape and CLI argument dispatch.
"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from types import SimpleNamespace

import pytest

from src import auto_promote as AP
from src.auto_promote import AutoPromoter, PromotionConfig, main
from src.model_registry import ABTest, ModelVersion

NOW = 1_000_000.0
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ---------------------------------------------------------------------------
# Hermetic collaborators
# ---------------------------------------------------------------------------

class FakeConfig:
    """Minimal Config stand-in: AutoPromoter only needs path("analysis_dir")."""

    def __init__(self, root):
        self.root = root

    def path(self, name):
        assert name == "analysis_dir"
        return str(self.root / "analysis")


class FakeRegistry:
    """Records calls and returns whatever behaviour a test assigns."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.registered = []
        self.promoted = []
        self.ab_starts = []
        self.metric_calls = []
        self.completed = []
        self.ab_tests = {}
        self.versions = {}
        self.active = None
        self.vid = "v-new"
        self.test_id = "ab-1"
        self.winner = None
        self.summary_result = {"total_versions": 0}

    def register(self, **kwargs):
        self.registered.append(kwargs)
        return self.vid

    def active_version(self):
        return self.active

    def start_ab_test(self, version_a, version_b):
        self.ab_starts.append((version_a, version_b))
        return self.test_id

    def promote(self, version_id):
        self.promoted.append(version_id)
        return True

    def get_ab_test(self, test_id):
        return self.ab_tests.get(test_id)

    def record_ab_metric(self, test_id, version, metric, value):
        self.metric_calls.append((test_id, version, metric, value))
        return True

    def complete_ab_test(self, test_id, metric="score"):
        self.completed.append((test_id, metric))
        return self.winner

    def get(self, version_id):
        return self.versions.get(version_id)

    def summary(self):
        return self.summary_result


class FakeFeedback:
    def __init__(self, cfg):
        self.cfg = cfg
        self.records = []
        self.summary_result = {"total_entries": 0}

    def record(self, **kwargs):
        self.records.append(kwargs)
        return "fb-1"

    def summary(self):
        return self.summary_result


class FakeAlerts:
    def __init__(self, cfg):
        self.cfg = cfg
        self.fired = []

    def fire(self, level, source, message):
        self.fired.append((level, source, message))


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """AutoPromoter wired to in-memory collaborators inside a temp root."""
    cfg = FakeConfig(tmp_path)
    made = {
        "registry": FakeRegistry(cfg),
        "feedback": FakeFeedback(cfg),
        "alerts": FakeAlerts(cfg),
    }
    monkeypatch.setattr(AP, "ModelRegistry", lambda c: made["registry"])
    monkeypatch.setattr(AP, "FeedbackCollector", lambda c: made["feedback"])
    monkeypatch.setattr(AP, "AlertManager", lambda c: made["alerts"])

    def build(promo_config=None, state=None):
        promoter = AutoPromoter(cfg, promo_config)
        if state is not None:
            promoter.state = dict(state)
        return promoter

    return SimpleNamespace(
        root=tmp_path,
        cfg=cfg,
        made=made,
        registry=lambda: made["registry"],
        feedback=lambda: made["feedback"],
        alerts=lambda: made["alerts"],
        state_path=str(tmp_path / "analysis" / "auto-promote-state.json"),
        build=build,
    )


@pytest.fixture
def frozen_clock(monkeypatch):
    """Replace only auto_promote's time module reference."""
    monkeypatch.setattr(AP, "time", SimpleNamespace(time=lambda: NOW))
    return NOW


def ab(a=(0.0, 0), b=(0.0, 0), *, status="running", start_time=None, test_id="ab-1"):
    """ABTest with (score_sum, score_count) pairs for each arm."""
    return ABTest(
        test_id=test_id,
        version_a="v-a",
        version_b="v-b",
        start_time=NOW if start_time is None else start_time,
        metrics_a={"score": a[0], "score_count": a[1]},
        metrics_b={"score": b[0], "score_count": b[1]},
        status=status,
    )


def ready(h, test_ab, *, promo_config=None, test_id="ab-1"):
    """Promoter with an active AB test registered in the fake registry."""
    promoter = h.build(
        promo_config,
        state={"active_ab_test": test_id, "last_promotion": 0, "last_rollback": 0},
    )
    h.registry().ab_tests[test_id] = test_ab
    return promoter


# ---------------------------------------------------------------------------
# PromotionConfig: pure data container
# ---------------------------------------------------------------------------

def test_promotion_config_defaults():
    c = PromotionConfig()
    assert is_dataclass(c)
    assert c.min_feedback_samples == 50
    assert c.min_score_threshold == 0.6
    assert c.max_regression == 0.1
    assert c.auto_rollback is True
    assert c.ab_test_duration_hours == 24.0


def test_promotion_config_asdict_is_json_serializable():
    c = PromotionConfig(
        min_feedback_samples=10,
        min_score_threshold=0.75,
        max_regression=0.05,
        auto_rollback=False,
        ab_test_duration_hours=2.5,
    )
    d = asdict(c)
    assert d == {
        "min_feedback_samples": 10,
        "min_score_threshold": 0.75,
        "max_regression": 0.05,
        "auto_rollback": False,
        "ab_test_duration_hours": 2.5,
    }
    assert json.loads(json.dumps(d)) == d


# ---------------------------------------------------------------------------
# Construction and state persistence
# ---------------------------------------------------------------------------

def test_init_wires_collaborators_and_default_state(harness):
    h = harness
    p = h.build()
    assert p.cfg is h.cfg
    assert p.config == PromotionConfig()
    assert p.registry is h.registry()
    assert p.feedback is h.feedback()
    assert p.alerts is h.alerts()
    assert p.state_path == h.state_path
    assert p.state == {"active_ab_test": None, "last_promotion": 0, "last_rollback": 0}


def test_explicit_promotion_config_is_used(harness):
    cfg = PromotionConfig(min_feedback_samples=7, auto_rollback=False)
    assert harness.build(cfg).config is cfg


def test_load_state_reads_existing_json(harness):
    h = harness
    (h.root / "analysis").mkdir()
    with open(h.state_path, "w") as f:
        json.dump({"active_ab_test": "ab-9", "last_promotion": 12, "extra": "kept"}, f)
    assert h.build().state == {
        "active_ab_test": "ab-9", "last_promotion": 12, "extra": "kept",
    }


def test_load_state_falls_back_on_corrupt_json(harness):
    h = harness
    (h.root / "analysis").mkdir()
    with open(h.state_path, "w") as f:
        f.write("{not json")
    assert h.build().state == {
        "active_ab_test": None, "last_promotion": 0, "last_rollback": 0,
    }


def test_save_state_writes_json_to_analysis_dir(harness):
    h = harness
    p = h.build()
    p.state["active_ab_test"] = "ab-3"
    p._save_state()
    with open(h.state_path) as f:
        assert json.load(f) == p.state


# ---------------------------------------------------------------------------
# register_and_test
# ---------------------------------------------------------------------------

def test_register_and_test_promotes_directly_without_active_model(harness):
    h = harness
    vid = h.build().register_and_test("label", "/ckpt", DEFAULT_BASE_MODEL, {"acc": 0.9})
    assert vid == "v-new"
    assert h.registry().registered == [{
        "label": "label", "checkpoint_path": "/ckpt", "base_model": DEFAULT_BASE_MODEL,
        "metrics": {"acc": 0.9}, "notes": "Auto-registered for A/B testing",
    }]
    assert h.registry().promoted == ["v-new"]
    assert h.registry().ab_starts == []
    assert h.alerts().fired == []


def test_register_and_test_passes_empty_metrics_by_default(harness):
    h = harness
    h.build().register_and_test("label", "/ckpt", "base")
    assert h.registry().registered[0]["metrics"] == {}


def test_register_and_test_starts_ab_against_active_model(harness):
    h = harness
    h.registry().active = ModelVersion(
        version_id="v-active", label="old", checkpoint_path="/old",
        base_model="base", created_at=0.0,
    )
    p = h.build()
    assert p.register_and_test("new", "/new", "base") == "v-new"
    assert h.registry().ab_starts == [("v-active", "v-new")]
    assert h.registry().promoted == []
    assert p.state["active_ab_test"] == "ab-1"
    with open(h.state_path) as f:
        assert json.load(f)["active_ab_test"] == "ab-1"
    assert h.alerts().fired == [
        ("info", "auto_promote", "A/B test started: v-active vs v-new"),
    ]


def test_register_and_test_falls_back_when_ab_cannot_start(harness):
    h = harness
    h.registry().active = ModelVersion(
        version_id="v-active", label="old", checkpoint_path="/old",
        base_model="base", created_at=0.0,
    )
    h.registry().test_id = None
    p = h.build()
    assert p.register_and_test("new", "/new", "base") == "v-new"
    assert h.registry().promoted == ["v-new"]
    assert p.state["active_ab_test"] is None
    assert h.alerts().fired == []


def test_register_and_test_skips_ab_for_same_active_version(harness):
    h = harness
    h.registry().vid = "v-active"
    h.registry().active = ModelVersion(
        version_id="v-active", label="old", checkpoint_path="/old",
        base_model="base", created_at=0.0,
    )
    h.build().register_and_test("new", "/new", "base")
    assert h.registry().ab_starts == []
    assert h.registry().promoted == ["v-active"]


# ---------------------------------------------------------------------------
# record_inference
# ---------------------------------------------------------------------------

def test_record_inference_forwards_all_fields_to_feedback(harness):
    h = harness
    h.build().record_inference("v-new", "ses-1", "in", "out", 0.8, ["verbose"])
    assert h.feedback().records == [{
        "session_id": "ses-1", "model_version": "v-new",
        "input_text": "in", "output_text": "out",
        "score": 0.8, "issues": ["verbose"],
    }]
    assert h.registry().metric_calls == []


def test_record_inference_defaults_issues_to_none(harness):
    h = harness
    h.build().record_inference("v-new", "ses-1", "in", "out", 0.5)
    assert h.feedback().records[0]["issues"] is None


def test_record_inference_updates_running_ab_metric(harness, frozen_clock):
    h = harness
    p = ready(h, ab())
    p.record_inference("v-b", "ses-2", "in", "out", 0.7)
    assert h.registry().metric_calls == [("ab-1", "v-b", "score", 0.7)]


def test_record_inference_ignores_nonrunning_ab(harness, frozen_clock):
    h = harness
    p = ready(h, ab(status="completed"))
    p.record_inference("v-a", "ses-3", "in", "out", 0.9)
    assert h.registry().metric_calls == []


def test_record_inference_ignores_unknown_test_id(harness):
    h = harness
    p = h.build(state={"active_ab_test": "missing", "last_promotion": 0, "last_rollback": 0})
    p.record_inference("v-a", "ses-4", "in", "out", 0.9)
    assert h.registry().metric_calls == []
    assert len(h.feedback().records) == 1


# ---------------------------------------------------------------------------
# check_promotion: gates
# ---------------------------------------------------------------------------

def test_check_promotion_without_active_test(harness, frozen_clock):
    h = harness
    result = h.build().check_promotion()
    assert result == {"action": "none", "details": "No active A/B test"}
    assert h.registry().completed == []


def test_check_promotion_clears_missing_ab_test(harness, frozen_clock):
    h = harness
    p = h.build(state={"active_ab_test": "ab-1", "last_promotion": 5, "last_rollback": 0})
    assert p.check_promotion() == {"action": "none", "details": "A/B test not running"}
    assert p.state["active_ab_test"] is None
    with open(h.state_path) as f:
        assert json.load(f)["active_ab_test"] is None


def test_check_promotion_clears_completed_ab_test(harness, frozen_clock):
    h = harness
    p = ready(h, ab(status="completed"))
    assert p.check_promotion()["details"] == "A/B test not running"
    assert p.state["active_ab_test"] is None


def test_check_promotion_insufficient_feedback(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(20.0, 10), b=(15.0, 10)))
    result = p.check_promotion()
    assert result == {"action": "none", "details": "Insufficient feedback: 20/50"}
    assert h.registry().completed == []
    assert p.state["active_ab_test"] == "ab-1"


def test_check_promotion_within_duration_needs_double_samples(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(45.0, 25), b=(40.0, 25), start_time=NOW - 3600))
    result = p.check_promotion()
    assert result == {"action": "none", "details": "Test still running: 1.0h / 24.0h"}
    assert h.registry().completed == []


def test_check_promotion_duration_elapsed_allows_minimum_samples(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(45.0, 25), b=(40.0, 25), start_time=NOW - 25 * 3600))
    h.registry().winner = "v-a"
    assert p.check_promotion()["action"] == "promoted"
    assert h.registry().completed == [("ab-1", "score")]


def test_check_promotion_double_samples_allow_early_completion(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(90.0, 50), b=(80.0, 50), start_time=NOW))
    h.registry().winner = "v-a"
    assert p.check_promotion()["action"] == "promoted"
    assert h.registry().completed == [("ab-1", "score")]


def test_check_promotion_custom_duration_and_sample_count(harness, frozen_clock):
    h = harness
    cfg = PromotionConfig(min_feedback_samples=4, ab_test_duration_hours=100.0)
    p = ready(h, ab(a=(3.6, 2), b=(3.4, 2), start_time=NOW - 3600), promo_config=cfg)
    assert p.check_promotion() == {
        "action": "none", "details": "Test still running: 1.0h / 100.0h",
    }


# ---------------------------------------------------------------------------
# check_promotion: cutover decisions
# ---------------------------------------------------------------------------

def test_check_promotion_promotes_above_threshold(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(90.0, 100), b=(80.0, 100)))
    h.registry().winner = "v-a"
    result = p.check_promotion()
    assert result == {"action": "promoted", "details": "Promoted v-a (score: 0.900)"}
    assert p.state == {"active_ab_test": None, "last_promotion": NOW, "last_rollback": 0}
    assert h.registry().promoted == []
    assert h.alerts().fired == [
        ("info", "auto_promote", "Model promoted: v-a (score: 0.900)"),
    ]


def test_check_promotion_threshold_boundary_is_not_below(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(60.0, 100), b=(50.0, 100)))
    h.registry().winner = "v-a"
    assert p.check_promotion()["action"] == "promoted"


def test_check_promotion_regression_boundary_is_not_regression(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(80.0, 100), b=(90.0, 100)))
    h.registry().winner = "v-a"
    assert p.check_promotion()["action"] == "promoted"


def test_check_promotion_below_threshold_rolls_back(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(50.0, 100), b=(40.0, 100)))
    h.registry().winner = "v-a"
    result = p.check_promotion()
    assert result == {
        "action": "rollback", "details": "Promoted v-b (winner v-a below threshold)",
    }
    assert h.registry().promoted == ["v-b"]
    assert p.state["last_rollback"] == NOW
    assert h.alerts().fired == [
        ("warning", "auto_promote",
         "New model v-a below threshold (0.500); rolled back to v-b"),
    ]


def test_check_promotion_below_threshold_without_rollback(harness, frozen_clock):
    h = harness
    cfg = PromotionConfig(auto_rollback=False)
    p = ready(h, ab(a=(50.0, 100), b=(40.0, 100)), promo_config=cfg)
    h.registry().winner = "v-a"
    result = p.check_promotion()
    assert result == {
        "action": "promoted_with_warning", "details": "Promoted v-a (below threshold)",
    }
    assert h.registry().promoted == []
    assert p.state["last_rollback"] == 0
    assert h.alerts().fired == []


def test_check_promotion_regression_rolls_back(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(90.0, 100), b=(70.0, 100)))
    h.registry().winner = "v-b"
    result = p.check_promotion()
    assert result == {"action": "rollback", "details": "Rolled back to v-a"}
    assert h.registry().promoted == ["v-a"]
    assert h.alerts().fired == [
        ("warning", "auto_promote",
         "Regression detected: v-b (0.700) < v-a (0.900)"),
    ]


def test_check_promotion_regression_without_rollback(harness, frozen_clock):
    h = harness
    cfg = PromotionConfig(auto_rollback=False)
    p = ready(h, ab(a=(90.0, 100), b=(70.0, 100)), promo_config=cfg)
    h.registry().winner = "v-b"
    result = p.check_promotion()
    assert result == {
        "action": "promoted_with_regression", "details": "Promoted v-b despite regression",
    }
    assert h.registry().promoted == []


def test_check_promotion_winner_b_uses_its_own_arm(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(90.0, 100), b=(95.0, 100)))
    h.registry().winner = "v-b"
    result = p.check_promotion()
    assert result == {"action": "promoted", "details": "Promoted v-b (score: 0.950)"}
    assert h.alerts().fired == [
        ("info", "auto_promote", "Model promoted: v-b (score: 0.950)"),
    ]


def test_check_promotion_no_winner_keeps_active_test(harness, frozen_clock):
    h = harness
    p = ready(h, ab(a=(90.0, 100), b=(80.0, 100)))
    assert p.check_promotion() == {"action": "none", "details": ""}
    assert p.state["active_ab_test"] == "ab-1"
    assert h.registry().promoted == []


def test_check_promotion_zero_counts_use_one_as_divisor(harness, frozen_clock):
    h = harness
    cfg = PromotionConfig(min_feedback_samples=0, ab_test_duration_hours=0.0)
    p = ready(h, ab(), promo_config=cfg)
    h.registry().winner = "v-a"
    result = p.check_promotion()
    assert result == {
        "action": "rollback", "details": "Promoted v-b (winner v-a below threshold)",
    }
    assert h.registry().promoted == ["v-b"]


def test_check_promotion_custom_thresholds(harness, frozen_clock):
    h = harness
    cfg = PromotionConfig(min_score_threshold=0.8, max_regression=0.5)
    p = ready(h, ab(a=(75.0, 100), b=(40.0, 100)), promo_config=cfg)
    h.registry().winner = "v-a"
    assert p.check_promotion()["action"] == "rollback"
    p2 = ready(h, ab(a=(85.0, 100), b=(40.0, 100)), promo_config=cfg)
    h.registry().winner = "v-a"
    assert p2.check_promotion()["action"] == "promoted"


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def test_status_uses_defaults_when_state_is_pristine(harness):
    h = harness
    assert h.build().status() == {
        "active_ab_test": None,
        "last_promotion": 0,
        "last_rollback": 0,
        "registry_summary": {"total_versions": 0},
        "feedback_summary": {"total_entries": 0},
    }


def test_status_reflects_state_and_collaborator_summaries(harness):
    h = harness
    h.registry().summary_result = {"total_versions": 4}
    h.feedback().summary_result = {"total_entries": 9}
    p = h.build(state={"active_ab_test": "ab-7", "last_promotion": 11, "last_rollback": 22})
    assert p.status() == {
        "active_ab_test": "ab-7",
        "last_promotion": 11,
        "last_rollback": 22,
        "registry_summary": {"total_versions": 4},
        "feedback_summary": {"total_entries": 9},
    }


# ---------------------------------------------------------------------------
# main(): pure argument dispatch with a fake promoter
# ---------------------------------------------------------------------------

@pytest.fixture
def cli(monkeypatch):
    made = {}

    class FakePromoter:
        def __init__(self, cfg):
            made["cfg"] = cfg
            made["instance"] = self
            self.calls = []

        def register_and_test(self, *args):
            self.calls.append(("register_and_test", args))
            return "v-new"

        def check_promotion(self):
            self.calls.append(("check_promotion", ()))
            return {"action": "promoted", "details": "ok"}

        def status(self):
            self.calls.append(("status", ()))
            return {"active_ab_test": None}

    sentinel_cfg = object()
    monkeypatch.setattr(AP, "load", lambda: sentinel_cfg)
    monkeypatch.setattr(AP, "AutoPromoter", FakePromoter)
    return SimpleNamespace(cfg=sentinel_cfg, instance=lambda: made["instance"])


def test_main_no_args_prints_help(cli, capsys):
    assert main([]) == 0
    assert cli.instance().calls == []
    assert "--register" in capsys.readouterr().out


def test_main_status(cli, capsys):
    assert main(["--status"]) == 0
    assert cli.instance().calls == [("status", ())]
    assert json.loads(capsys.readouterr().out) == {"active_ab_test": None}


def test_main_check(cli, capsys):
    assert main(["--check"]) == 0
    assert cli.instance().calls == [("check_promotion", ())]
    out = capsys.readouterr().out
    assert "Action: promoted" in out
    assert "Details: ok" in out


def test_main_register_requires_label_and_checkpoint(cli, capsys):
    assert main(["--register"]) == 1
    assert cli.instance().calls == []
    assert "--label and --checkpoint required" in capsys.readouterr().out


def test_main_register_uses_defaults(cli, capsys):
    assert main(["--register", "--label", "new", "--checkpoint", "/ckpt"]) == 0
    assert cli.instance().calls == [
        ("register_and_test", ("new", "/ckpt", DEFAULT_BASE_MODEL)),
    ]
    assert "[promote] Registered: v-new" in capsys.readouterr().out


def test_main_register_honours_base_model(cli):
    main(["--register", "--label", "new", "--checkpoint", "/ckpt",
          "--base-model", "custom/model"])
    assert cli.instance().calls == [
        ("register_and_test", ("new", "/ckpt", "custom/model")),
    ]


def test_main_unknown_flag_exits():
    with pytest.raises(SystemExit):
        main(["--not-a-flag"])
