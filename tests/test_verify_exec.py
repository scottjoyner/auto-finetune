"""Hermetic tests for src.verify_exec's helpers.

Nothing here starts a real subprocess or touches a path outside ``tmp_path``:
``subprocess.run``, the sandbox runner, the file replay and the check runner
are mocked whenever the real implementation would have side effects. Shell
tool replays are therefore tested as pure log/reasoning helpers.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from contextlib import contextmanager
from unittest.mock import MagicMock, call, patch

import pytest

from src import verify_exec
from src.verify_exec import (
    _BLOCK,
    _command_safe,
    _replay_exec,
    _run_in_sandbox,
    verify_all_exec,
    verify_task_exec,
)


def _tool(name, inp=None, out=None):
    p = {"type": "tool", "tool": name}
    if inp is not None:
        p["input"] = inp
    if out is not None:
        p["output"] = out
    return p


def _text(role, text):
    return {"role": role, "parts": [{"type": "text", "text": text}]}


def _assistant(*parts):
    return {"role": "assistant", "parts": list(parts)}


@contextmanager
def _workspace(path):
    """Stand-in for tempfile.TemporaryDirectory yielding a known path."""
    yield path


# --- _command_safe ----------------------------------------------------------

def test_denylist_is_compiled_patterns():
    assert _BLOCK
    assert all(isinstance(rx, re.Pattern) and rx.flags & re.I for rx in _BLOCK)


@pytest.mark.parametrize("cmd", [
    "rm -rf /tmp/x",
    "rm -fr /tmp/x",
    "rm -r /tmp/x",
    "sudo whoami",
    "mkfs.ext4 /dev/x",
    "dd if=/dev/zero of=x",
    "shutdown now",
    "reboot",
    "halt",
    "git push origin main",
    "git commit --force",
    "git reset --hard",
    "echo x > /dev/sda",
    "cat /dev/hdb > x",
    "cat /dev/nvme0n1 > x",
    "echo x > /media/scott/data",
    "ssh host",
    "scp a host:b",
    "nc -l 1234",
    "netcat -l 1234",
    "curl http://example.invalid/x",
    "wget http://example.invalid/x",
    "git clone http://example.invalid/r",
    "pip install thing",
    "npm install thing",
    "apt install thing",
    "yum install thing",
    "brew install thing",
    "docker run thing",
    "chmod -R 777 .",
    "chown -R user .",
])
def test_command_safe_blocks_denylisted_commands(cmd):
    ok, why = _command_safe(cmd)
    assert ok is False
    assert why.startswith("blocked:")
    assert why != "blocked:"


def test_command_safe_denylist_is_case_insensitive():
    ok, why = _command_safe("SUDO rm -RF /tmp/x")
    assert ok is False and "rm -RF" in why


@pytest.mark.parametrize("cmd", [None, "", "   ", 42, [], b"echo hi"])
def test_command_safe_rejects_empty_or_non_string(cmd):
    assert _command_safe(cmd) == (False, "empty")


@pytest.mark.parametrize("cmd", [
    'echo "hi" > out.txt',
    "cat <<EOF > f\nline\nEOF",
    "echo hi 2>/dev/null",
    "echo /home/user > out.txt",
    "cat /etc/hosts > hosts.txt",
    "git status --short",
    "echo forced",
    "python -c 'print(1)'",
    "make -j2",
    'echo "a;b|c&d"',
])
def test_command_safe_allows_benign_commands(cmd):
    assert _command_safe(cmd) == (True, "")


# --- _run_in_sandbox --------------------------------------------------------

def test_run_in_sandbox_invokes_bash_with_expected_arguments():
    completed = MagicMock(returncode=0, stdout="out\n", stderr="err\n")
    with patch.object(verify_exec.subprocess, "run", return_value=completed) as run:
        rc, output = _run_in_sandbox("echo hi", "/ws", 7)
    assert (rc, output) == (0, "out\nerr\n")
    run.assert_called_once_with(
        ["bash", "-c", "echo hi"],
        cwd="/ws",
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=7,
    )


def test_run_in_sandbox_keeps_only_last_2000_output_chars():
    long_stdout = "x" * 1999 + "A" * 100
    completed = MagicMock(returncode=1, stdout=long_stdout, stderr="E")
    with patch.object(verify_exec.subprocess, "run", return_value=completed):
        rc, output = _run_in_sandbox("cmd", "/ws", 1)
    assert rc == 1
    assert output == (long_stdout + "E")[-2000:]
    assert len(output) == 2000


def test_run_in_sandbox_maps_timeout():
    err = subprocess.TimeoutExpired(["bash", "-c", "sleep 10"], 3)
    with patch.object(verify_exec.subprocess, "run", side_effect=err):
        assert _run_in_sandbox("sleep 10", "/ws", 3) == (124, "timeout")


def test_run_in_sandbox_maps_unexpected_error():
    with patch.object(verify_exec.subprocess, "run", side_effect=OSError("no exec")):
        assert _run_in_sandbox("cmd", "/ws", 3) == (1, "error:no exec")


# --- _replay_exec -----------------------------------------------------------

def test_replay_exec_runs_recognized_tools_in_order():
    rec = {"messages": [
        _text("user", "run a few commands"),
        _assistant(
            _tool("bash", {"command": "echo one"}),
            _tool("TERMINAL", {"command": "echo two"}),
            _tool("sh", {"command": "echo three"}),
            _tool("zsh", {"command": "echo four"}),
            _tool("execute", {"command": "echo five"}),
            _tool("shell", {"command": "echo six"}),
        ),
    ]}
    codes = [0, 1, 2, 0, 0, 0]
    with patch.object(verify_exec, "_run_in_sandbox",
                      side_effect=[(c, "") for c in codes]) as run:
        assert _replay_exec(rec, "/ws", 5) == [f"rc={c}" for c in codes]
    assert run.call_args_list == [
        call(f"echo {word}", "/ws", 5)
        for word in ("one", "two", "three", "four", "five", "six")
    ]


def test_replay_exec_ignores_non_execution_parts():
    rec = {"messages": [
        _text("user", "edit a file"),
        _assistant(
            {"type": "text", "text": "thinking"},
            {"type": "reasoning", "text": "thinking harder"},
            _tool("edit", {"file": "a.txt", "new_string": "x"}),
            _tool("write", {"path": "a.txt", "content": "x"}),
            _tool("python", {"code": "print(1)"}),
            _tool(""),
        ),
    ]}
    with patch.object(verify_exec, "_run_in_sandbox") as run:
        assert _replay_exec(rec, "/ws", 5) == []
    run.assert_not_called()


def test_replay_exec_without_messages():
    with patch.object(verify_exec, "_run_in_sandbox") as run:
        assert _replay_exec({}, "/ws", 5) == []
    run.assert_not_called()


@pytest.mark.parametrize("inp", [
    {},
    None,
    {"command": None},
    {"command": 3},
    {"command": {"nested": "not a string"}},
])
def test_replay_exec_skips_non_string_commands(inp):
    part = {"type": "tool", "tool": "bash"}
    if inp is not None:
        part["input"] = inp
    rec = {"messages": [_assistant(part)]}
    with patch.object(verify_exec, "_run_in_sandbox") as run:
        assert _replay_exec(rec, "/ws", 5) == []
    run.assert_not_called()


@pytest.mark.parametrize("code", [
    "print('hi')",
    "x = 1\ny = 2\nprint(x + y)",
    "echo 'quotes' \"and doubles\"",
])
def test_replay_exec_execute_code_is_passed_as_python_c_repr(code):
    rec = {"messages": [_assistant(_tool("execute_code", {"code": code}))]}
    with patch.object(verify_exec, "_run_in_sandbox",
                      return_value=(0, "")) as run:
        assert _replay_exec(rec, "/ws", 5) == ["rc=0"]
    run.assert_called_once_with("python -c " + repr(code), "/ws", 5)


def test_replay_exec_skips_non_string_execute_code():
    rec = {"messages": [_assistant(_tool("execute_code", {"code": 42}))]}
    with patch.object(verify_exec, "_run_in_sandbox") as run:
        assert _replay_exec(rec, "/ws", 5) == []
    run.assert_not_called()


def test_replay_exec_logs_skipped_commands_without_running_them():
    rec = {"messages": [_assistant(
        _tool("bash", {"command": "rm -rf /tmp/x"}),
        _tool("bash", {"command": "echo ok"}),
    )]}
    with patch.object(verify_exec, "_run_in_sandbox",
                      return_value=(0, "")) as run:
        assert _replay_exec(rec, "/ws", 5) == ["skip:blocked:rm -rf", "rc=0"]
    run.assert_called_once_with("echo ok", "/ws", 5)


def test_replay_exec_uses_guard_verdict_from_command_safe():
    rec = {"messages": [_assistant(_tool("bash", {"command": "some command"}))]}
    with patch.object(verify_exec, "_command_safe",
                      return_value=(False, "blocked:policy")) as guard, \
         patch.object(verify_exec, "_run_in_sandbox") as run:
        assert _replay_exec(rec, "/ws", 9) == ["skip:blocked:policy"]
    guard.assert_called_once_with("some command")
    run.assert_not_called()


# --- verify_task_exec -------------------------------------------------------

def test_verify_task_exec_missing_session_does_no_work():
    task = {"task_id": "auto-opencode-missing", "checks": [
        {"kind": "file_contains", "path": "x.txt"}]}
    with patch.object(verify_exec.tempfile, "TemporaryDirectory") as td, \
         patch.object(verify_exec, "_replay_file_ops") as static, \
         patch.object(verify_exec, "_replay_exec") as rex, \
         patch.object(verify_exec, "_run_check") as chk:
        res = verify_task_exec(task, {})
    assert res == {"task_id": "auto-opencode-missing", "ok": False,
                   "reason": "source session not found", "replayed": [],
                   "checks": []}
    td.assert_not_called()
    static.assert_not_called()
    rex.assert_not_called()
    chk.assert_not_called()


def test_verify_task_exec_uses_parsed_session_and_passes_timeout():
    rec = {"messages": []}
    task = {"task_id": "auto-opencode-s1", "bucket": "shell",
            "difficulty": "easy", "checks": [
                {"kind": "file_contains", "path": "a.txt"},
                {"kind": "file_contains", "path": "b.txt"},
            ]}
    with patch.object(verify_exec.tempfile, "TemporaryDirectory") as td, \
         patch.object(verify_exec, "_replay_file_ops",
                      return_value=["a.txt"]) as static, \
         patch.object(verify_exec, "_replay_exec",
                      return_value=["rc=0"]) as rex, \
         patch.object(verify_exec, "_run_check",
                      side_effect=[(True, "ok"), (False, "snippet not in b.txt")]) as chk:
        td.return_value.__enter__.return_value = "/sandbox"
        res = verify_task_exec(task, {"s1": rec}, timeout=4)
    assert res == {
        "task_id": "auto-opencode-s1", "source": "opencode", "bucket": "shell",
        "difficulty": "easy", "ok": False, "reason": "snippet not in b.txt",
        "replayed_static": ["a.txt"], "replayed_exec": ["rc=0"],
        "checks": [
            {"kind": "file_contains", "ok": True, "detail": "ok"},
            {"kind": "file_contains", "ok": False,
             "detail": "snippet not in b.txt"},
        ],
    }
    td.assert_called_once_with()
    static.assert_called_once_with(rec, "/sandbox")
    rex.assert_called_once_with(rec, "/sandbox", 4)
    assert chk.call_args_list == [call(c, "/sandbox") for c in task["checks"]]


@pytest.mark.parametrize("outcomes, expected_ok, expected_reason", [
    ([(True, "ok"), (True, "ok")], True, "ok"),
    ([(False, "first failed"), (False, "second failed")], False,
     "first failed; second failed"),
    ([(True, "ok"), (False, "bad"), (True, "ok")], False, "bad"),
    ([], False, "no checks"),
])
def test_verify_task_exec_reason_from_checks(outcomes, expected_ok,
                                              expected_reason):
    task = {"task_id": "auto-hermes-h9", "checks": [
        {"kind": "file_contains", "path": f"f{i}.txt"}
        for i in range(len(outcomes))]}
    with patch.object(verify_exec.tempfile, "TemporaryDirectory",
                      lambda: _workspace("/ws")), \
         patch.object(verify_exec, "_replay_file_ops", return_value=[]), \
         patch.object(verify_exec, "_replay_exec", return_value=[]), \
         patch.object(verify_exec, "_run_check", side_effect=outcomes):
        res = verify_task_exec(task, {"h9": {"messages": []}}, timeout=1)
    assert res["ok"] is expected_ok
    assert res["reason"] == expected_reason


def test_verify_task_exec_end_to_end_without_subprocess(tmp_path):
    """The original echo-redirect scenario, with the shell call faked out."""
    def fake_run(cmd, cwd, timeout):
        with open(os.path.join(cwd, "out.txt"), "w", encoding="utf-8") as f:
            f.write("hello world")
        return 0, ""

    rec = {"source": "opencode", "session_id": "s1", "messages": [
        _text("user", "make out.txt"),
        _assistant(_tool("terminal", {"command": 'echo "hello world" > out.txt'})),
    ]}
    task = {"task_id": "auto-opencode-s1", "bucket": "shell",
            "difficulty": "easy", "checks": [
                {"kind": "file_contains", "path": "out.txt",
                 "expect": "hello world"}]}
    with patch.object(verify_exec.tempfile, "TemporaryDirectory",
                      lambda: _workspace(str(tmp_path))), \
         patch.object(verify_exec, "_run_in_sandbox",
                      side_effect=fake_run) as run:
        res = verify_task_exec(task, {"s1": rec}, timeout=10)
    assert res["ok"] is True
    assert res["reason"] == "ok"
    assert res["replayed_exec"] == ["rc=0"]
    assert res["checks"] == [{"kind": "file_contains", "ok": True,
                              "detail": "ok"}]
    run.assert_called_once_with('echo "hello world" > out.txt', str(tmp_path), 10)


def test_verify_task_exec_skips_blocked_command_end_to_end(tmp_path):
    rec = {"source": "opencode", "session_id": "s2", "messages": [
        _text("user", "nuke it"),
        _assistant(_tool("terminal", {"command": "rm -rf /home/x"})),
    ]}
    task = {"task_id": "auto-opencode-s2", "bucket": "shell",
            "difficulty": "easy", "checks": [
                {"kind": "file_contains", "path": "x.txt", "expect": "y"}]}
    with patch.object(verify_exec.tempfile, "TemporaryDirectory",
                      lambda: _workspace(str(tmp_path))), \
         patch.object(verify_exec, "_run_in_sandbox") as run:
        res = verify_task_exec(task, {"s2": rec}, timeout=10)
    assert res["ok"] is False
    assert res["replayed_exec"] == ["skip:blocked:rm -rf"]
    run.assert_not_called()


# --- verify_all_exec --------------------------------------------------------

def test_verify_all_exec_loads_tasks_skips_blank_lines_and_passes_timeout(tmp_path):
    tasks_path = tmp_path / "tasks.jsonl"
    tasks = [
        {"task_id": "auto-hermes-h1", "checks": []},
        {"task_id": "auto-hermes-h2", "checks": []},
    ]
    tasks_path.write_text(
        json.dumps(tasks[0]) + "\n\n   \n" + json.dumps(tasks[1]) + "\n",
        encoding="utf-8",
    )
    sessions = {"h1": {"messages": []}, "h2": {"messages": []}}
    results = [{"task_id": "auto-hermes-h1", "ok": True},
               {"task_id": "auto-hermes-h2", "ok": False}]
    with patch.object(verify_exec, "load_session_map",
                      return_value=sessions) as load, \
         patch.object(verify_exec, "verify_task_exec",
                      side_effect=results) as verify:
        assert verify_all_exec(str(tasks_path), "/cleaned", timeout=5) == results
    load.assert_called_once_with("/cleaned")
    assert verify.call_args_list == [
        call(tasks[0], sessions, timeout=5),
        call(tasks[1], sessions, timeout=5),
    ]


def test_verify_all_exec_with_no_tasks(tmp_path):
    tasks_path = tmp_path / "empty.jsonl"
    tasks_path.write_text("\n\n", encoding="utf-8")
    with patch.object(verify_exec, "load_session_map", return_value={}) as load, \
         patch.object(verify_exec, "verify_task_exec") as verify:
        assert verify_all_exec(str(tasks_path), "/cleaned") == []
    load.assert_called_once_with("/cleaned")
    verify.assert_not_called()
