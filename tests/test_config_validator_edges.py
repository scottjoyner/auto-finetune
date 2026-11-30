"""Hermetic edge-case tests for ``src.config_validator.validate()``.

Every ``cfg`` here is a fake, dict-backed stand-in exposing only the small
surface ``validate()`` consumes: ``get(*keys, default=...)`` and, optionally,
``path(name)``. No real ``Config.load()``, no config.yaml, no network, no GPU,
no DB connections. The only filesystem touch is ``tmp_path`` (kept on the
scratch mount by exporting TMPDIR when running pytest) for the two optional
DB-existence checks.
"""
from __future__ import annotations

import pytest

from src.config_validator import (
    REQUIRED_PATHS,
    VALID_BACKENDS,
    VALID_FORMATS,
    validate,
    validate_and_report,
)


class FakeCfg:
    """Config stand-in with dict-backed ``get()`` and ``path()``."""

    def __init__(self, raw=None, paths=None):
        self.raw = dict(raw or {})
        self._paths = dict(paths or {})

    def get(self, *keys, default=None):
        node = self.raw
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def path(self, name):
        # Absent entries return None, deliberately driving the "Missing path"
        # branch rather than Config's on-disk fallback.
        return self._paths.get(name)


class GetOnlyCfg:
    """Stand-in with no ``.path()`` at all: exercises the ``hasattr`` fallback."""

    def __init__(self, raw=None):
        self.raw = dict(raw or {})

    def get(self, *keys, default=None):
        node = self.raw
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


def abs_paths(tmp_path):
    return {name: str(tmp_path / name) for name in REQUIRED_PATHS}


def minimal(**overrides):
    """A fully valid baseline raw dict; override whole sections as needed."""
    raw = {
        "train": {"backend": "auto", "model_name": "m", "max_seq_length": 8},
        "sources": {"opencode": {"enabled": False}, "hermes": {"enabled": False}},
        "extract": {"min_messages": 0},
        "clean": {"max_chars_per_message": 1},
        "format": {"template": "chatml"},
    }
    for key, value in overrides.items():
        raw[key] = value
    return raw


def valid_cfg(tmp_path, **overrides):
    return FakeCfg(minimal(**overrides), abs_paths(tmp_path))


# --- required paths -------------------------------------------------------

def test_baseline_has_no_issues(tmp_path):
    assert validate(valid_cfg(tmp_path)) == []


def test_missing_path_method_reports_every_required_path():
    issues = validate(GetOnlyCfg(minimal()))
    assert issues == [f"Missing path: {p}" for p in REQUIRED_PATHS]


def test_missing_path_values_are_reported_in_order(tmp_path):
    paths = abs_paths(tmp_path)
    del paths["cleaned_dir"]
    del paths["analysis_dir"]
    assert validate(FakeCfg(minimal(), paths)) == [
        "Missing path: cleaned_dir",
        "Missing path: analysis_dir",
    ]


@pytest.mark.parametrize("bad", ["data/raw", ".", "", "~/data", "relative/x"])
def test_relative_paths_are_rejected(tmp_path, bad):
    paths = abs_paths(tmp_path)
    paths["raw_dir"] = bad
    assert validate(FakeCfg(minimal(), paths)) == [f"Path not absolute: raw_dir={bad}"]


# --- train: backend / model_name / max_seq_length -------------------------

@pytest.mark.parametrize("backend", sorted(VALID_BACKENDS))
def test_all_valid_backends_accepted(tmp_path, backend):
    raw = minimal(train={"backend": backend, "model_name": "m", "max_seq_length": 8})
    assert validate(valid_cfg(tmp_path, train=raw["train"])) == []


@pytest.mark.parametrize("backend", ["", None, "UNSLOTH", "transformers", 42])
def test_invalid_backend_reported(tmp_path, backend):
    cfg = valid_cfg(tmp_path, train={
        "backend": backend, "model_name": "m", "max_seq_length": 8,
    })
    issues = validate(cfg)
    assert len(issues) == 1
    assert issues[0].startswith(f"Invalid backend: {backend} ")
    assert "must be one of" in issues[0]
    for name in VALID_BACKENDS:
        assert name in issues[0]


def test_missing_train_section_reports_model_and_max_seq(tmp_path):
    assert validate(valid_cfg(tmp_path, train=None)) == [
        "Missing train.model_name",
        "Invalid max_seq_length: 0",
    ]


@pytest.mark.parametrize("model_name", [None, "", 0])
def test_falsy_model_name_reported(tmp_path, model_name):
    cfg = valid_cfg(tmp_path, train={"model_name": model_name, "max_seq_length": 8})
    assert validate(cfg) == ["Missing train.model_name"]


@pytest.mark.parametrize("bad", [None, 0, -1, "8192", 8192.0, [], {}])
def test_invalid_max_seq_length_reported(tmp_path, bad):
    cfg = valid_cfg(tmp_path, train={
        "backend": "auto", "model_name": "m", "max_seq_length": bad,
    })
    assert validate(cfg) == [f"Invalid max_seq_length: {bad}"]


def test_bool_true_max_seq_length_accepted_as_int(tmp_path):
    # isinstance(True, int) is True and True < 1 is False: pin actual behavior.
    cfg = valid_cfg(tmp_path, train={
        "backend": "auto", "model_name": "m", "max_seq_length": True,
    })
    assert validate(cfg) == []


# --- LFM3-specific branches ----------------------------------------------

@pytest.mark.parametrize("name", [
    "LiquidAI/LFM3-1.7B", "lfm3", "My-LFM3-Model", "local/LFM3",
])
def test_lfm3_over_limit_reported(tmp_path, name):
    cfg = valid_cfg(tmp_path, train={
        "model_name": name, "max_seq_length": 8192, "load_in_4bit": False,
    })
    assert validate(cfg) == [
        "LFM3 model max_seq_length must be <= 4096 "
        "(LFM3 practical limit), got 8192"
    ]


def test_lfm3_at_limit_with_4bit_off_is_clean(tmp_path):
    cfg = valid_cfg(tmp_path, train={
        "model_name": "lfm3", "max_seq_length": 4096, "load_in_4bit": False,
    })
    assert validate(cfg) == []


@pytest.mark.parametrize("load_in_4bit", [True, None, 0, 1, "False", []])
def test_lfm3_4bit_warning_when_not_explicitly_false(tmp_path, load_in_4bit):
    cfg = valid_cfg(tmp_path, train={
        "model_name": "LiquidAI/LFM3-1.7B",
        "max_seq_length": 2048,
        "load_in_4bit": load_in_4bit,
    })
    assert validate(cfg) == [
        "Warning: LFM3 model should set load_in_4bit=False "
        "(LFM3 fits in bf16)"
    ]


def test_lfm3_defaults_to_4bit_warning(tmp_path):
    # load_in_4bit is absent -> .get(..., True) -> warning.
    cfg = valid_cfg(tmp_path, train={"model_name": "lfm3", "max_seq_length": 2048})
    assert validate(cfg) == [
        "Warning: LFM3 model should set load_in_4bit=False "
        "(LFM3 fits in bf16)"
    ]


def test_lfm3_combined_limit_and_warning_order(tmp_path):
    cfg = valid_cfg(tmp_path, train={
        "model_name": "LiquidAI/LFM3-1.7B",
        "max_seq_length": 8192,
        "load_in_4bit": True,
    })
    assert validate(cfg) == [
        "LFM3 model max_seq_length must be <= 4096 "
        "(LFM3 practical limit), got 8192",
        "Warning: LFM3 model should set load_in_4bit=False "
        "(LFM3 fits in bf16)",
    ]


def test_lfm3_invalid_max_seq_does_not_emit_limit_issue(tmp_path):
    cfg = valid_cfg(tmp_path, train={
        "model_name": "lfm3", "max_seq_length": "8192", "load_in_4bit": False,
    })
    # The >4096 check is guarded by isinstance(int); only the type error remains.
    assert validate(cfg) == ["Invalid max_seq_length: 8192"]


def test_non_lfm3_large_seq_has_no_lfm3_issues(tmp_path):
    cfg = valid_cfg(tmp_path, train={
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "max_seq_length": 32768,
    })
    assert validate(cfg) == []


# --- sources / optional DB paths ------------------------------------------

@pytest.mark.parametrize("sources", [{}, None])
def test_no_sources_configured(tmp_path, sources):
    assert validate(valid_cfg(tmp_path, sources=sources)) == ["No sources configured"]


def test_sources_without_db_paths_is_valid(tmp_path):
    cfg = valid_cfg(tmp_path, sources={"opencode": {}, "hermes": {}})
    assert validate(cfg) == []


def test_missing_opencode_db_reported_when_enabled_by_default(tmp_path):
    db = str(tmp_path / "missing-opencode.db")
    cfg = valid_cfg(tmp_path, sources={
        "opencode": {"db_path": db}, "hermes": {"enabled": False},
    })
    assert validate(cfg) == [f"OpenCode DB not found: {db}"]


def test_existing_opencode_db_accepted(tmp_path):
    db = tmp_path / "opencode.db"
    db.write_text("")
    cfg = valid_cfg(tmp_path, sources={
        "opencode": {"db_path": str(db)}, "hermes": {"enabled": False},
    })
    assert validate(cfg) == []


def test_disabled_opencode_skips_db_check(tmp_path):
    db = str(tmp_path / "missing-opencode.db")
    cfg = valid_cfg(tmp_path, sources={
        "opencode": {"enabled": False, "db_path": db},
        "hermes": {"enabled": False},
    })
    assert validate(cfg) == []


def test_missing_hermes_state_db_reported_when_enabled_by_default(tmp_path):
    db = str(tmp_path / "missing-state.db")
    cfg = valid_cfg(tmp_path, sources={
        "opencode": {"enabled": False}, "hermes": {"state_db": db},
    })
    assert validate(cfg) == [f"Hermes state.db not found: {db}"]


def test_existing_hermes_state_db_accepted(tmp_path):
    db = tmp_path / "state.db"
    db.write_text("")
    cfg = valid_cfg(tmp_path, sources={
        "opencode": {"enabled": False}, "hermes": {"state_db": str(db)},
    })
    assert validate(cfg) == []


def test_disabled_hermes_skips_state_db_check(tmp_path):
    db = str(tmp_path / "missing-state.db")
    cfg = valid_cfg(tmp_path, sources={
        "opencode": {"enabled": False},
        "hermes": {"enabled": False, "state_db": db},
    })
    assert validate(cfg) == []


def test_both_missing_dbs_reported_together(tmp_path):
    opencode_db = str(tmp_path / "no-opencode.db")
    hermes_db = str(tmp_path / "no-hermes.db")
    cfg = valid_cfg(tmp_path, sources={
        "opencode": {"db_path": opencode_db},
        "hermes": {"state_db": hermes_db},
    })
    assert validate(cfg) == [
        f"OpenCode DB not found: {opencode_db}",
        f"Hermes state.db not found: {hermes_db}",
    ]


# --- extract / clean / format ---------------------------------------------

@pytest.mark.parametrize("bad", [-1, -100, "2", 2.5, None])
def test_invalid_min_messages_reported(tmp_path, bad):
    cfg = valid_cfg(tmp_path, extract={"min_messages": bad})
    assert validate(cfg) == [f"Invalid min_messages: {bad}"]


def test_missing_extract_section_is_valid(tmp_path):
    assert validate(valid_cfg(tmp_path, extract=None)) == []


@pytest.mark.parametrize("bad", [None, 0, -1, "32000", 32000.0])
def test_invalid_max_chars_reported(tmp_path, bad):
    cfg = valid_cfg(tmp_path, clean={"max_chars_per_message": bad})
    assert validate(cfg) == [f"Invalid max_chars_per_message: {bad}"]


def test_missing_clean_section_is_invalid(tmp_path):
    assert validate(valid_cfg(tmp_path, clean=None)) == [
        "Invalid max_chars_per_message: 0"
    ]


@pytest.mark.parametrize("bad", ["", None, "CHATML", "bogus", 7])
def test_invalid_format_template_reported(tmp_path, bad):
    cfg = valid_cfg(tmp_path, format={"template": bad})
    assert validate(cfg) == [f"Invalid format template: {bad}"]


@pytest.mark.parametrize("template", sorted(VALID_FORMATS))
def test_all_valid_format_templates_accepted(tmp_path, template):
    cfg = valid_cfg(tmp_path, format={"template": template})
    assert validate(cfg) == []


def test_missing_format_section_defaults_to_chatml(tmp_path):
    assert validate(valid_cfg(tmp_path, format=None)) == []


# --- validate_and_report (thin wrapper) ----------------------------------

def test_report_valid_prints_success(tmp_path, capsys):
    assert validate_and_report(valid_cfg(tmp_path)) is True
    assert capsys.readouterr().out == "[config] Configuration valid\n"


def test_report_invalid_prints_each_issue(tmp_path, capsys):
    cfg = valid_cfg(tmp_path,
                    train={"model_name": "", "max_seq_length": 0},
                    sources={},
                    clean={"max_chars_per_message": 0},
                    format={"template": "bogus"})
    assert validate_and_report(cfg) is False
    assert capsys.readouterr().out.splitlines() == [
        "[config] Validation issues:",
        "  - Missing train.model_name",
        "  - Invalid max_seq_length: 0",
        "  - No sources configured",
        "  - Invalid max_chars_per_message: 0",
        "  - Invalid format template: bogus",
    ]
