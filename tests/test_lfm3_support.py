"""LFM3 support helpers."""
import os
from unittest.mock import MagicMock, call, mock_open, patch

import pytest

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


# --- mock-based coverage of patch_if_lfm3 / load_lfm3_chat_template ----------
#
# These pin the delegation and candidate-resolution behaviour without mutating
# transformers' global class state or depending on a model dir on disk.


def test_patch_if_lfm3_calls_patcher_only_for_lfm3_names():
    import src.lfm3_support as support

    with patch.object(support, "patch_transformers_for_lfm3") as patcher:
        assert support.patch_if_lfm3("LiquidAI/LFM3-1.7B") is True
        patcher.assert_called_once_with()

        assert support.patch_if_lfm3("Qwen/Qwen2.5-0.5B-Instruct") is False
        assert support.patch_if_lfm3("LFM2-8B") is False
        assert support.patch_if_lfm3("") is False
        assert support.patch_if_lfm3(None) is False
        patcher.assert_called_once_with()

        assert support.patch_if_lfm3("/models/LFM3-1.7B") is True
        assert patcher.call_count == 2


def test_patch_if_lfm3_propagates_patcher_failure():
    import src.lfm3_support as support

    with patch.object(
        support,
        "patch_transformers_for_lfm3",
        side_effect=RuntimeError("patch failed"),
    ) as patcher:
        with pytest.raises(RuntimeError, match="patch failed"):
            support.patch_if_lfm3("LFM3-1.7B")
        patcher.assert_called_once_with()


class _DummyTokenizer:
    """Tokenizer stand-in that records the assigned chat template."""

    def __init__(self):
        self.chat_template = None


def _fake_os(isfile):
    """Mock of the module's ``os`` with real join and a controlled isfile."""
    fake = MagicMock()
    fake.path.join.side_effect = os.path.join
    if callable(isfile):
        fake.path.isfile.side_effect = isfile
    else:
        fake.path.isfile.return_value = isfile
    return fake


def test_load_lfm3_chat_template_reads_first_candidate_with_mocks():
    import src.lfm3_support as support

    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    expected = os.path.join("LiquidAI/LFM3-1.7B", "chat_template.jinja")
    fake_os = _fake_os(lambda p: p == expected)
    tok = _DummyTokenizer()

    with patch.object(support, "os", fake_os), \
         patch("builtins.open", mock_open(read_data=template)) as mocked_open:
        assert support.load_lfm3_chat_template(tok, "LiquidAI/LFM3-1.7B") is True

    assert tok.chat_template == template
    mocked_open.assert_called_once_with(expected, encoding="utf-8")
    mocked_open().read.assert_called_once_with()
    assert fake_os.path.isfile.call_args_list == [call(expected)]


def test_load_lfm3_chat_template_checks_candidates_in_order_with_mocks():
    import src.lfm3_support as support

    template = "TEMPLATE"
    pinned = "/pinned/LFM3-1.7B"
    expected = os.path.join(pinned, "chat_template.jinja")
    checked = []

    def isfile(path):
        checked.append(path)
        return path == expected

    tok = _DummyTokenizer()
    with patch.object(support, "os", _fake_os(isfile)), \
         patch.object(support, "LFM3_MODEL_LOCAL_PATH", pinned), \
         patch("builtins.open", mock_open(read_data=template)) as mocked_open:
        assert support.load_lfm3_chat_template(
            tok, "/missing/LFM3", "/extra/LFM3"
        ) is True

    assert checked == [
        os.path.join("/missing/LFM3", "chat_template.jinja"),
        expected,
    ]
    mocked_open.assert_called_once_with(expected, encoding="utf-8")
    assert tok.chat_template == template


def test_load_lfm3_chat_template_falls_back_to_extra_base_with_mocks():
    import src.lfm3_support as support

    template = "EXTRA TEMPLATE"
    pinned = "/pinned/LFM3-1.7B"
    extra = "/adapter/out/LFM3"
    expected = os.path.join(extra, "chat_template.jinja")
    fake_os = _fake_os(lambda p: p == expected)
    tok = _DummyTokenizer()

    with patch.object(support, "os", fake_os), \
         patch.object(support, "LFM3_MODEL_LOCAL_PATH", pinned), \
         patch("builtins.open", mock_open(read_data=template)) as mocked_open:
        assert support.load_lfm3_chat_template(tok, "/missing/LFM3", extra) is True

    mocked_open.assert_called_once_with(expected, encoding="utf-8")
    assert tok.chat_template == template
    assert [c.args[0] for c in fake_os.path.isfile.call_args_list] == [
        os.path.join("/missing/LFM3", "chat_template.jinja"),
        os.path.join(pinned, "chat_template.jinja"),
        expected,
    ]


def test_load_lfm3_chat_template_fails_closed_and_lists_candidates_with_mocks():
    import src.lfm3_support as support

    pinned = "/pinned/LFM3-1.7B"
    tok = _DummyTokenizer()

    with patch.object(support, "os", _fake_os(False)), \
         patch.object(support, "LFM3_MODEL_LOCAL_PATH", pinned), \
         patch("builtins.open", mock_open()) as mocked_open:
        with pytest.raises(FileNotFoundError) as exc:
            support.load_lfm3_chat_template(tok, "/missing/LFM3", "/extra/LFM3")

    message = str(exc.value)
    assert "/missing/LFM3/chat_template.jinja" in message
    assert os.path.join(pinned, "chat_template.jinja") in message
    assert "/extra/LFM3/chat_template.jinja" in message
    assert tok.chat_template is None
    mocked_open.assert_not_called()


def test_load_lfm3_chat_template_skips_file_io_for_non_lfm3():
    import src.lfm3_support as support

    fake_os = _fake_os(True)
    tok = _DummyTokenizer()

    with patch.object(support, "os", fake_os), \
         patch("builtins.open", mock_open()) as mocked_open:
        assert support.load_lfm3_chat_template(
            tok, "Qwen/Qwen2.5-0.5B-Instruct"
        ) is False

    fake_os.path.join.assert_not_called()
    fake_os.path.isfile.assert_not_called()
    mocked_open.assert_not_called()
    assert tok.chat_template is None
