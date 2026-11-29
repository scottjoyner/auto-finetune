"""LFM3 support helpers."""
from src.lfm3_support import (
    get_lfm3_config_overrides,
    is_lfm3_model,
    LFM3_MODEL_LOCAL_PATH,
)


def test_is_lfm3_model_matches_name_and_path():
    assert is_lfm3_model("LiquidAI/LFM3-1.7B")
    assert is_lfm3_model("lfm3")
    assert is_lfm3_model("/media/scott/data/finetune-staging/models/LFM3-1.7B")
    assert not is_lfm3_model("Qwen/Qwen2.5-0.5B-Instruct")
    assert not is_lfm3_model(None)
    assert not is_lfm3_model("")


def test_local_path_points_at_model_dir():
    assert "LFM3-1.7B" in LFM3_MODEL_LOCAL_PATH


def test_lfm3_config_overrides_are_pinned():
    assert get_lfm3_config_overrides() == {
        "max_seq_length": 4096,
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "load_in_4bit": False,
        "use_gradient_checkpointing": True,
    }


def test_patch_if_lfm3_returns_false_for_non_lfm3():
    from src.lfm3_support import patch_if_lfm3
    assert patch_if_lfm3("Qwen/Qwen2.5-0.5B-Instruct") is False


def test_load_lfm3_chat_template_returns_false_for_non_lfm3():
    from src.lfm3_support import load_lfm3_chat_template
    class Dummy:
        pass
    d = Dummy()
    assert load_lfm3_chat_template(d, "Qwen/Qwen2.5-0.5B-Instruct") is False


def test_patch_if_lfm3_true_for_lfm3_name():
    from src.lfm3_support import patch_if_lfm3
    # Should not raise; returns True for LFM3 names
    assert patch_if_lfm3("LiquidAI/LFM3-1.7B") is True


def test_load_lfm3_chat_template_applies_for_lfm3_path():
    from src.lfm3_support import load_lfm3_chat_template, LFM3_MODEL_LOCAL_PATH
    import os
    if not os.path.isdir(LFM3_MODEL_LOCAL_PATH):
        import pytest
        pytest.skip("LFM3 model dir missing")
    class Dummy:
        chat_template = None
    d = Dummy()
    assert load_lfm3_chat_template(d, LFM3_MODEL_LOCAL_PATH) is True
    assert d.chat_template is not None


def test_load_lfm3_chat_template_fails_closed_when_missing(monkeypatch):
    """No inline fallback: train and eval must not silently disagree."""
    import pytest
    import src.lfm3_support as support

    monkeypatch.setattr(support, "LFM3_MODEL_LOCAL_PATH", "/nonexistent/lfm3")

    class Dummy:
        chat_template = None

    with pytest.raises(FileNotFoundError):
        support.load_lfm3_chat_template(Dummy(), "/also-missing/LFM3-1.7B")


def test_load_lfm3_chat_template_fails_closed_with_mocked_missing_files(monkeypatch):
    """Real helper + mocked file IO: no template anywhere means a hard failure.

    Train and eval must not silently disagree via an inline fallback template.
    When every candidate path fails ``isfile``, the real helper raises
    ``FileNotFoundError``, never opens a file, and leaves the tokenizer's
    ``chat_template`` untouched.
    """
    import os
    from unittest.mock import patch

    import pytest

    import src.lfm3_support as support

    checked = []

    def fake_isfile(path):
        checked.append(path)
        return False

    monkeypatch.setattr(support.os.path, "isfile", fake_isfile)

    class Dummy:
        chat_template = None

    d = Dummy()
    with patch("builtins.open", side_effect=AssertionError("no template to read")):
        with pytest.raises(FileNotFoundError) as exc:
            support.load_lfm3_chat_template(d, "LiquidAI/LFM3-1.7B", "/extra/base")

    assert d.chat_template is None
    assert all(path.endswith("chat_template.jinja") for path in checked)
    assert checked == [
        os.path.join("LiquidAI/LFM3-1.7B", "chat_template.jinja"),
        os.path.join(support.LFM3_MODEL_LOCAL_PATH, "chat_template.jinja"),
        os.path.join("/extra/base", "chat_template.jinja"),
    ]
    error = str(exc.value)
    assert "chat_template.jinja" in error
    assert "/extra/base" in error  # extra bases must be reported too


def test_load_lfm3_chat_template_fails_closed_when_template_is_not_a_file(monkeypatch):
    """A directory named chat_template.jinja is not a template: fail closed.

    The helper gates on ``isfile`` (not ``exists``); a path that exists but is
    not a regular file must still raise rather than silently setting a template.
    """
    import pytest

    import src.lfm3_support as support

    monkeypatch.setattr(support.os.path, "exists", lambda path: True)
    monkeypatch.setattr(support.os.path, "isfile", lambda path: False)

    class Dummy:
        chat_template = None

    d = Dummy()
    with pytest.raises(FileNotFoundError):
        support.load_lfm3_chat_template(d, "LiquidAI/LFM3-1.7B")
    assert d.chat_template is None
