"""Offline regressions for alert identity and acknowledgement persistence."""
from unittest.mock import Mock, patch

from src.alerting import AlertManager


def manager(tmp_path):
    cfg = Mock()
    cfg.path.return_value = str(tmp_path)
    return AlertManager(cfg)


def test_acknowledgement_survives_reload(tmp_path):
    am = manager(tmp_path)
    with patch.object(am, "_notify"):
        aid = am.fire("warning", "test", "event")
    assert am.acknowledge(aid)
    restored = manager(tmp_path)
    assert restored.summary()["total"] == 1
    assert restored.unacknowledged() == []
    assert restored.recent()[0].acknowledged


def test_same_clock_tick_has_distinct_ids(tmp_path):
    am = manager(tmp_path)
    with patch.object(am, "_notify"), patch("src.alerting.time.time", return_value=1234.567):
        first = am.fire("warning", "test", "first")
        second = am.fire("warning", "test", "second")
    assert first != second
    assert am.acknowledge(second)
    assert [a.message for a in am.unacknowledged()] == ["first"]
    restored = manager(tmp_path)
    assert [a.message for a in restored.unacknowledged()] == ["first"]
