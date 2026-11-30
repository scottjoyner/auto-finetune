"""Hermetic tests for src.notify.main (the notify CLI handler).

Every way the handler can reach outside the process is replaced:

* delivery channels are in-memory recorders, so no notify-send subprocess,
  HTTP request or SMTP socket is opened;
* the clock is a module-local fake, so timestamps are fixed and no wall clock
  or timezone-dependent formatting leaks into assertions;
* config paths live under tmp_path, with an explicit notify.log_dir so nothing
  is written to the checkout's default analysis directory;
* the low-level subprocess / urlopen / smtplib.SMTP primitives are tripwires:
  if a future change bypasses a channel recorder, the test fails loudly
  instead of talking to the host.
"""
from __future__ import annotations

import json
import os
import smtplib
import subprocess
import time as _real_time
from types import SimpleNamespace

import pytest

from src import notify as N
from src.config import Config


class _Clock:
    """Fixed clock, swapped in for notify.time (not the global time module)."""

    NOW = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC

    def time(self):
        return self.NOW

    @staticmethod
    def localtime(ts=None):
        return _real_time.gmtime(_Clock.NOW if ts is None else ts)

    @staticmethod
    def strftime(fmt, tm):
        # struct_time from gmtime() carries its own fields, so this is
        # timezone-independent even though the formatting helper is shared.
        return _real_time.strftime(fmt, tm)


def _bomb(name):
    def fail(*args, **kwargs):
        raise AssertionError(f"hermetic test: {name} must not be called")
    return fail


@pytest.fixture(autouse=True)
def no_external_io(monkeypatch):
    """Tripwires for the primitives the delivery channels sit on top of."""
    monkeypatch.setattr(N, "subprocess", SimpleNamespace(
        run=_bomb("subprocess.run"),
        TimeoutExpired=subprocess.TimeoutExpired,
    ))
    monkeypatch.setattr(N, "urlopen", _bomb("urlopen"))
    monkeypatch.setattr(smtplib, "SMTP", _bomb("smtplib.SMTP"))


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(N, "time", c)
    return c


@pytest.fixture
def cfg(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    notify_log_dir = tmp_path / "notification-log"
    return Config(raw={
        "paths": {"analysis_dir": str(analysis)},
        "notify": {
            "desktop": True,
            "webhook_url": "",
            "email_to": "",
            "log_dir": str(notify_log_dir),
        },
    })


class _Channels:
    def __init__(self):
        self.desktop: list[tuple[str, str]] = []
        self.webhook: list[tuple[str, object]] = []
        self.email: list[tuple] = []
        self.desktop_ok = True
        self.webhook_ok = True
        self.email_ok = True

    def send_desktop(self, title, message):
        self.desktop.append((title, message))
        return self.desktop_ok

    def send_webhook(self, url, notification):
        self.webhook.append((url, notification))
        return self.webhook_ok

    def send_email(self, to, subject, body, **kwargs):
        self.email.append((to, subject, body, kwargs))
        return self.email_ok


@pytest.fixture
def channels(monkeypatch):
    c = _Channels()
    monkeypatch.setattr(N, "send_desktop", c.send_desktop)
    monkeypatch.setattr(N, "send_webhook", c.send_webhook)
    monkeypatch.setattr(N, "send_emailsmtp", c.send_email)
    return c


def _log_path(cfg):
    return os.path.join(cfg.get("notify", "log_dir"), "notifications.jsonl")


def _write_history(cfg, rows):
    path = _log_path(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for event, message, ts, severity in rows:
            f.write(json.dumps({
                "event": event, "message": message, "timestamp": ts,
                "severity": severity, "data": None,
            }) + "\n")


# --- help / command dispatch ------------------------------------------------

def test_help_lists_commands_and_events(cfg, capsys):
    assert N.main(cfg, ["cli", "notify-help"]) == 0
    out = capsys.readouterr().out
    assert "notify --event=<name> --message=<text>" in out
    assert "notify-history [--limit=N]" in out
    assert "training_failed" in out and "deploy_failed" in out


def test_unknown_command_prints_help(cfg, capsys):
    assert N.main(cfg, ["cli", "not-a-command"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Commands:")
    assert "notify-history" in out


@pytest.mark.parametrize("argv", [[], ["cli"]])
def test_missing_command_defaults_to_history(cfg, capsys, argv):
    assert N.main(cfg, argv) == 0
    assert "no notifications" in capsys.readouterr().out


# --- notify command ---------------------------------------------------------

def test_notify_dispatch_passes_exact_arguments(cfg, monkeypatch, capsys):
    # Pure dispatch: no channel, no clock read, no file write.
    seen = {}

    def fake_send(c, event, message, data=None):
        seen.update(cfg=c, event=event, message=message, data=data)
        return {"log": True}

    monkeypatch.setattr(N, "send_notification", fake_send)
    rc = N.main(cfg, ["cli", "notify", "--event=deploy_failed",
                      "--message=node down", '--data={"node": "n2"}'])
    assert rc == 0
    assert seen == {"cfg": cfg, "event": "deploy_failed",
                    "message": "node down", "data": {"node": "n2"}}
    assert "[notify] deploy_failed: node down" in capsys.readouterr().out


def test_notify_parses_event_and_data_into_log(cfg, channels, capsys):
    rc = N.main(cfg, ["cli", "notify", "--event=training_failed",
                      "--message=it broke", '--data={"loss": 0.5}'])
    assert rc == 0
    assert channels.desktop == [("auto-finetune: training_failed", "it broke")]
    hist = N.get_notification_history(cfg)
    assert len(hist) == 1
    assert hist[0]["event"] == "training_failed"
    assert hist[0]["severity"] == "error"      # from EVENT_SEVERITY
    assert hist[0]["data"] == {"loss": 0.5}
    assert hist[0]["timestamp"] == _Clock.NOW
    out = capsys.readouterr().out
    assert "[notify] training_failed: it broke" in out
    assert "desktop: OK" in out
    assert "log: OK" in out


def test_notify_defaults_to_info_event_and_no_data(cfg, channels):
    assert N.main(cfg, ["cli", "notify", "--message=hello"]) == 0
    hist = N.get_notification_history(cfg)
    assert hist[0]["event"] == "info"
    assert hist[0]["severity"] == "info"
    assert hist[0]["data"] is None


def test_notify_accepts_valid_json_scalar_data(cfg, channels):
    assert N.main(cfg, ["cli", "notify", "--message=m", "--data=42"]) == 0
    assert N.get_notification_history(cfg)[0]["data"] == 42


def test_notify_reports_each_channel_status(cfg, channels, capsys):
    cfg.raw["notify"].update({
        "webhook_url": "http://example.invalid/hook",
        "email_to": "ops@example.invalid",
    })
    channels.webhook_ok = False
    channels.email_ok = False
    assert N.main(cfg, ["cli", "notify", "--message=boom"]) == 0
    out = capsys.readouterr().out
    assert "  desktop: OK" in out
    assert "  webhook: FAIL" in out
    assert "  email: FAIL" in out
    assert "  log: OK" in out
    assert channels.webhook[0][0] == "http://example.invalid/hook"
    assert channels.email[0][0] == "ops@example.invalid"


def test_notify_channel_failures_still_log(cfg, channels, capsys):
    channels.desktop_ok = False
    assert N.main(cfg, ["cli", "notify", "--message=boom"]) == 0
    out = capsys.readouterr().out
    assert "  desktop: FAIL" in out
    assert "  log: OK" in out
    assert len(N.get_notification_history(cfg)) == 1


def test_notify_desktop_can_be_disabled(cfg, channels, capsys):
    cfg.raw["notify"]["desktop"] = False
    assert N.main(cfg, ["cli", "notify", "--message=quiet"]) == 0
    assert channels.desktop == []
    assert "desktop:" not in capsys.readouterr().out
    assert len(N.get_notification_history(cfg)) == 1


def test_notify_writes_only_to_configured_log_dir(cfg, channels):
    assert N.main(cfg, ["cli", "notify", "--message=here"]) == 0
    assert os.path.isfile(_log_path(cfg))
    default_log = os.path.join(cfg.path("analysis_dir"), "notifications",
                               "notifications.jsonl")
    assert not os.path.exists(default_log)


@pytest.mark.parametrize("argv", [
    ["cli", "notify"],
    ["cli", "notify", "--message="],
])
def test_notify_requires_nonempty_message(cfg, channels, capsys, argv):
    assert N.main(cfg, argv) == 2
    assert "requires --message" in capsys.readouterr().out
    assert channels.desktop == []
    assert channels.webhook == []
    assert channels.email == []
    assert N.get_notification_history(cfg) == []


def test_notify_rejects_invalid_data_json(cfg, channels, capsys):
    assert N.main(cfg, ["cli", "notify", "--message=m", "--data={nope"]) == 2
    assert "--data must be valid JSON" in capsys.readouterr().out
    assert channels.desktop == []
    assert N.get_notification_history(cfg) == []


def test_data_error_precedes_message_check(cfg, capsys):
    # --data is parsed in the argv loop, before the notify branch checks
    # --message; the parse error is the one the operator should see.
    assert N.main(cfg, ["cli", "notify", "--data=oops"]) == 2
    out = capsys.readouterr().out
    assert "--data must be valid JSON" in out
    assert "requires --message" not in out


def test_notify_email_channel_success(cfg, monkeypatch, capsys):
    # Deliberately not using `channels`: exercise the real send_emailsmtp
    # against a fake SMTP context manager so no socket is opened.
    monkeypatch.setattr(N, "send_desktop", lambda *a: True)
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            sent.append((host, port, timeout))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def send_message(self, msg):
            sent.append(msg["To"])

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    cfg.raw["notify"].update({
        "email_to": "ops@example.invalid",
        "smtp_host": "mail.invalid",
        "smtp_port": 2525,
    })
    assert N.main(cfg, ["cli", "notify", "--message=hello"]) == 0
    assert "  email: OK" in capsys.readouterr().out
    assert ("mail.invalid", 2525, 10) in sent
    assert "ops@example.invalid" in sent


# --- notify-history command -------------------------------------------------

def test_history_empty(cfg, capsys):
    assert N.main(cfg, ["cli", "notify-history"]) == 0
    assert "no notifications" in capsys.readouterr().out


def test_history_formats_severity_timestamp_and_message(cfg, capsys):
    _write_history(cfg, [("training_failed", "it broke", 1000.0, "error")])
    assert N.main(cfg, ["cli", "notify-history"]) == 0
    out = capsys.readouterr().out
    assert "[notify-history] 1 recent notifications:" in out
    ts = N.time.strftime("%Y-%m-%d %H:%M", N.time.localtime(1000.0))
    assert f"[error] {ts} training_failed: it broke" in out


def test_history_respects_limit_flag(cfg, capsys):
    _write_history(cfg, [(f"e{i}", f"m{i}", float(i), "info") for i in range(5)])
    assert N.main(cfg, ["cli", "notify-history", "--limit=2"]) == 0
    out = capsys.readouterr().out
    assert "[notify-history] 2 recent notifications:" in out
    assert "e3: m3" in out and "e4: m4" in out
    assert "e2:" not in out


def test_history_default_limit_is_fifty(cfg, capsys):
    _write_history(cfg, [(f"e{i}", f"m{i}", float(i), "info") for i in range(60)])
    assert N.main(cfg, ["cli", "notify-history"]) == 0
    out = capsys.readouterr().out
    assert "[notify-history] 50 recent notifications:" in out
    assert "e9:" not in out
    assert "e10: m10" in out


@pytest.mark.parametrize("flag,err", [
    ("--limit=abc", "--limit must be an integer"),
    ("--limit=0", "--limit must be >= 1"),
    ("--limit=-3", "--limit must be >= 1"),
])
def test_history_rejects_invalid_limit(cfg, capsys, flag, err):
    assert N.main(cfg, ["cli", "notify-history", flag]) == 2
    out = capsys.readouterr().out
    assert out.startswith("[error]")
    assert err in out


def test_history_bad_limit_does_not_read_log(cfg, monkeypatch):
    monkeypatch.setattr(N, "get_notification_history",
                        _bomb("get_notification_history"))
    assert N.main(cfg, ["cli", "notify-history", "--limit=0"]) == 2


def test_history_passes_limit_to_reader(cfg, monkeypatch, capsys):
    seen = {}

    def fake_reader(c, limit):
        seen.update(cfg=c, limit=limit)
        return []

    monkeypatch.setattr(N, "get_notification_history", fake_reader)
    assert N.main(cfg, ["cli", "notify-history", "--limit=7"]) == 0
    assert seen == {"cfg": cfg, "limit": 7}
    assert "no notifications" in capsys.readouterr().out
