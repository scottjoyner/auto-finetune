"""Hermetic tests for the pure helpers in src.subagent_harness.

No model, GPU, network or real subagent process is used: driver factories and
task runners are injected fakes, and every filesystem write stays under
tmp_path. The helpers covered here are the deterministic schema, validation,
coercion, formatting and JSON-RPC pieces shared by all harness profiles.
"""
from __future__ import annotations

import io
import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from src import bench, subagent_harness as H
from src.bench import TaskResult


class _Driver:
    """Minimal stand-in for ModelDriver; records how it was constructed."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _ctx(tmp_path, /, **overrides):
    """A context rooted in tmp_path with an injected fake driver factory."""
    defaults = {
        "profile": H.LOCAL_PROFILE,
        "make_driver": lambda **kwargs: _Driver(**kwargs),
        "run_one": lambda driver, task, model_name, runner_name, **kwargs: TaskResult(
            task_id=task.id, kind=task.kind, model=model_name, runner=runner_name),
        "root": tmp_path / "sandbox",
    }
    defaults.update(overrides)
    return H.HarnessContext(**defaults)


# ── schema helpers ──────────────────────────────────────────────────────────────
def test_tool_schema_defaults_required_to_empty_list():
    spec = H._tool_schema("x", "desc", {"a": {"type": "string"}})
    assert spec == {
        "name": "x",
        "description": "desc",
        "inputSchema": {"type": "object",
                        "properties": {"a": {"type": "string"}}, "required": []},
    }


def test_tool_schema_keeps_declared_required_fields():
    spec = H._tool_schema("x", "desc", {"a": {"type": "string"}}, ["a"])
    assert spec["inputSchema"]["required"] == ["a"]


def test_direct_tool_specs_returns_known_tools_in_requested_order():
    specs = H.direct_tool_specs(("list", "unknown", "bash", "write"))
    assert [spec["name"] for spec in specs] == ["list", "bash", "write"]
    by_name = {spec["name"]: spec for spec in specs}
    assert by_name["bash"]["inputSchema"]["required"] == ["command"]
    assert by_name["write"]["inputSchema"]["required"] == ["filePath", "content"]
    assert {"filePath", "path", "content"} <= set(
        by_name["write"]["inputSchema"]["properties"])
    assert by_name["list"]["inputSchema"]["properties"] == {"path": {"type": "string"}}


def test_direct_tool_specs_edit_accepts_both_tool_call_dialects():
    spec = H.direct_tool_specs(["edit"])[0]
    props = spec["inputSchema"]["properties"]
    assert {"filePath", "path", "oldText", "oldString", "newText", "newString"} <= set(props)
    assert spec["inputSchema"]["required"] == ["filePath"]


def test_direct_tool_specs_empty_input():
    assert H.direct_tool_specs([]) == []


def test_task_properties_base_set_and_extra_override():
    props = H._task_properties({"prompt": {"type": "integer"}, "extra": {"type": "boolean"}})
    assert props["prompt"] == {"type": "integer"}
    assert props["extra"] == {"type": "boolean"}
    assert {"task_id", "kind", "max_turns", "checks", "tools", "gen_max_tokens"} <= set(props)


def test_task_schema_required_default_and_override():
    schema = H._task_schema("description")
    assert schema["properties"]["prompt"]["type"] == "string"
    assert schema["required"] == ["prompt"]
    assert H._task_schema("description", required=["prompt", "model_path"])["required"] == [
        "prompt", "model_path"]


# ── profile helpers ─────────────────────────────────────────────────────────────
def test_profile_tool_spec_uses_input_schema():
    spec = H.MINICPM5_PROFILE.tool_spec()
    assert spec["name"] == H.MINICPM5_PROFILE.tool_name == "run_task"
    assert spec["description"] == H.MINICPM5_PROFILE.description
    assert spec["inputSchema"]["properties"] == H.MINICPM5_PROFILE.input_schema["properties"]
    assert spec["inputSchema"]["required"] == ["prompt"]


@pytest.mark.parametrize("args, expected", [
    ({"model_name": "explicit", "model_path": "/p", "model": "m"}, "explicit"),
    ({"model_path": "/p", "model": "m"}, "/p"),
    ({"model": "m"}, "m"),
    ({}, "RefinedToolCallV5-3b"),
])
def test_profile_model_name_precedence(args, expected):
    assert H.LOCAL_PROFILE.model_name(args) == expected


def test_profile_model_name_falls_back_to_server_name():
    bare = replace(H.LOCAL_PROFILE, default_model="")
    assert bare.model_name({}) == bare.server_name
    assert bare.model_name({"model_name": "", "model_path": None}) == bare.server_name


def test_profile_runner_name_falls_back_to_profile_name():
    assert H.LOCAL_PROFILE.runner_name() == "subagent"
    assert replace(H.LOCAL_PROFILE, default_runner="").runner_name() == "local"


def test_harness_profiles_registry():
    assert set(H.HARNESS_PROFILES) == {"local", "minicpm5", "lfm25", "api-tools", "hermes"}
    assert all(p.server_version == "2.0.0" for p in H.HARNESS_PROFILES.values())
    assert H.HARNESS_PROFILES["local"].driver_arg_names == ("model_path", "variant", "rocm")
    assert H.HARNESS_PROFILES["minicpm5"].direct_tools == H.DEFAULT_TOOLS
    assert H.HARNESS_PROFILES["minicpm5"].transcript_tail == 6
    assert H.HARNESS_PROFILES["hermes"].tool_name == "hermes_task"


# ── signature-adaptive call helpers ─────────────────────────────────────────────
def test_call_factory_passes_all_kwargs_when_factory_accepts_them():
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return "built"

    assert H._call_factory(factory, {"a": 1, "b": 2}) == "built"
    assert seen == {"a": 1, "b": 2}


def test_call_factory_passes_exactly_declared_keywords():
    def factory(a, b):
        return a + b

    assert H._call_factory(factory, {"a": 2, "b": 3}) == 5


def test_call_factory_falls_back_to_positional_args_for_extra_kwargs():
    def factory(a, b, c):
        return (a, b, c)

    assert H._call_factory(factory, {"a": 1, "b": 2, "c": 3, "ignored": 4}) == (1, 2, 3)


def test_call_factory_filters_kwargs_when_no_positional_values_exist():
    def factory(a=0, b=0):
        return (a, b)

    assert H._call_factory(factory, {"unrelated": 7}) == (0, 0)


def test_call_factory_signature_error_falls_back_to_kwargs(monkeypatch):
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)

    def boom(_):
        raise TypeError("no signature")

    monkeypatch.setattr(H.inspect, "signature", boom)
    H._call_factory(factory, {"a": 1})
    assert seen == {"a": 1}


def _run_one_capture(seen):
    def run_one(driver, task, model_name, runner_name, **kwargs):
        seen.update(driver=driver, task=task, model_name=model_name,
                    runner_name=runner_name, kwargs=kwargs)
        return "ran"
    return run_one


def test_invoke_run_one_passes_sandbox_root_and_token_budget(tmp_path):
    seen = {}
    driver, task, root = _Driver(), object(), tmp_path
    assert H._invoke_run_one(_run_one_capture(seen), driver, task, "m", "r", root, 99) == "ran"
    assert seen == {"driver": driver, "task": task, "model_name": "m", "runner_name": "r",
                    "kwargs": {"sandbox_root": root, "gen_max_tokens": 99}}


def test_invoke_run_one_supports_named_keywords():
    seen = {}

    def run_one(driver, task, model_name, runner_name, sandbox_root, gen_max_tokens):
        seen.update(sandbox_root=sandbox_root, gen_max_tokens=gen_max_tokens)

    H._invoke_run_one(run_one, _Driver(), object(), "m", "r", Path("/tmp/sb"), 17)
    assert seen == {"sandbox_root": Path("/tmp/sb"), "gen_max_tokens": 17}


def test_invoke_run_one_drops_unsupported_keywords():
    seen = {}

    def run_one(driver, task, model_name, runner_name):
        seen["args"] = (driver, task, model_name, runner_name)

    H._invoke_run_one(run_one, "d", "t", "m", "r", Path("/tmp/sb"), 17)
    assert seen["args"] == ("d", "t", "m", "r")


def test_invoke_run_one_signature_error_uses_kwargs(monkeypatch):
    seen = {}

    def run_one(*args, **kwargs):
        seen.update(args=args, kwargs=kwargs)

    def boom(_):
        raise ValueError("no signature")

    monkeypatch.setattr(H.inspect, "signature", boom)
    H._invoke_run_one(run_one, "d", "t", "m", "r", Path("/tmp/sb"), 17)
    assert seen["args"] == ("d", "t", "m", "r")
    assert seen["kwargs"] == {"sandbox_root": Path("/tmp/sb"), "gen_max_tokens": 17}


# ── result coercion ─────────────────────────────────────────────────────────────
def test_coerce_result_passes_task_result_through():
    result = TaskResult(task_id="t", kind="exec", model="m", runner="r", completed=True)
    assert H._coerce_result(result, object(), "other", "other") is result


def test_coerce_result_from_dict_prefers_api_calls():
    task = bench.Task(id="tid", kind="replay", prompt="p")
    result = H._coerce_result(
        {"completed": 1, "api_calls": 4, "turns": 9}, task, "model-x", "runner-x")
    assert result.task_id == "tid" and result.kind == "replay"
    assert result.model == "model-x" and result.runner == "runner-x"
    assert result.completed is True and result.turns == 4 and result.error == ""


def test_coerce_result_from_dict_defaults():
    task = bench.Task(id="tid", prompt="p")
    result = H._coerce_result({}, task, "m", "r")
    assert (result.completed, result.turns, result.error) == (False, 0, "")


def test_coerce_result_unknown_shape_reports_runner_error():
    result = H._coerce_result(None, bench.Task(id="tid", prompt="p"), "m", "r")
    assert result.error == "runner returned no result"
    assert result.task_id == "tid" and result.model == "m"


# ── integer validation ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("value, expected", [
    (None, 8), ("5", 5), (2.9, 2), (True, 1), (H.MAX_TURNS, H.MAX_TURNS),
])
def test_parse_int_accepts_valid_values(value, expected):
    assert H._parse_int(value, 8, "max_turns") == expected


@pytest.mark.parametrize("value", [0, -1, H.MAX_TURNS + 1, "abc", object()])
def test_parse_int_rejects_out_of_range_or_non_integer(value):
    with pytest.raises(ValueError, match="max_turns"):
        H._parse_int(value, 8, "max_turns")


def test_parse_int_honours_custom_maximum_and_bad_default():
    assert H._parse_int("32768", 512, "gen_max_tokens", maximum=32768) == 32768
    with pytest.raises(ValueError, match="gen_max_tokens must be between 1 and 32768"):
        H._parse_int(None, 0, "gen_max_tokens", maximum=32768)


# ── context helpers ─────────────────────────────────────────────────────────────
def test_sandbox_root_creates_lazy_root_once(tmp_path):
    calls = []

    def factory():
        calls.append(1)
        return tmp_path / "generated"

    ctx = H.HarnessContext(root_factory=factory)
    root = ctx.sandbox_root()
    assert root == tmp_path / "generated" and root.is_dir()
    assert ctx.sandbox_root() == root
    assert len(calls) == 1


def test_sandbox_root_uses_injected_root_without_factory(tmp_path):
    def factory():
        raise AssertionError("root_factory must not be called")

    ctx = H.HarnessContext(root=tmp_path / "given", root_factory=factory)
    assert ctx.sandbox_root() == tmp_path / "given"
    assert (tmp_path / "given").is_dir()


def test_default_root_uses_prefixed_temp_dir(monkeypatch, tmp_path):
    seen = {}

    def fake_mkdtemp(prefix):
        seen["prefix"] = prefix
        return str(tmp_path)

    monkeypatch.setattr(H.tempfile, "mkdtemp", fake_mkdtemp)
    assert H._default_root() == tmp_path
    assert seen["prefix"] == "subagent-"


def test_resolve_driver_reuses_injected_driver_without_overrides(tmp_path):
    injected = _Driver(source="injected")
    ctx = _ctx(tmp_path, driver=injected)
    assert ctx.resolve_driver({"prompt": "x"}) is injected


def test_resolve_driver_override_builds_fresh_driver(tmp_path):
    injected = _Driver(source="injected")
    ctx = _ctx(tmp_path, driver=injected)
    built = ctx.resolve_driver({"model_path": "/new", "variant": "base"})
    assert built is not injected and built.kwargs["model_path"] == "/new"


def test_resolve_driver_respects_allow_driver_override_false(tmp_path):
    injected = _Driver()
    profile = replace(H.LOCAL_PROFILE, allow_driver_override=False)
    ctx = _ctx(tmp_path, profile=profile, driver=injected)
    assert ctx.resolve_driver({"model_path": "/new"}) is injected


def test_resolve_driver_requires_factory(tmp_path):
    ctx = _ctx(tmp_path, make_driver=None)
    with pytest.raises(ValueError, match="no driver factory"):
        ctx.resolve_driver({"prompt": "x"})


def test_resolve_driver_merges_defaults_and_applies_driver_defaults(tmp_path):
    def factory(**kwargs):
        return _Driver(**kwargs)

    ctx = _ctx(tmp_path, profile=H.MINICPM5_PROFILE, make_driver=factory,
               default_kwargs={"api_key": "default-key", "prompt": "ignored"})
    driver = ctx.resolve_driver({"base_url": "http://x", "model": "m", "prompt": "p"})
    assert driver.kwargs == {"api_key": "default-key", "prompt": "ignored",
                             "base_url": "http://x", "model": "m", "temperature": 0.0}


def test_resolve_driver_applies_local_driver_defaults(tmp_path):
    seen = {}
    ctx = _ctx(tmp_path, make_driver=lambda **kwargs: seen.update(kwargs) or _Driver())
    ctx.resolve_driver({"model_path": "/m"})
    assert seen == {"model_path": "/m", "variant": "auto", "rocm": False}


# ── task validation and execution ───────────────────────────────────────────────
def test_run_harness_task_rejects_non_dict_args(tmp_path):
    with pytest.raises(ValueError, match="must be an object"):
        H.run_harness_task(_ctx(tmp_path), ["not", "an", "object"])


@pytest.mark.parametrize("prompt", [None, "", "   ", 7])
def test_run_harness_task_requires_nonblank_string_prompt(tmp_path, prompt):
    ctx = _ctx(tmp_path, profile=H.MINICPM5_PROFILE)
    with pytest.raises(ValueError, match="prompt required"):
        H.run_harness_task(ctx, {"prompt": prompt})


def test_run_harness_task_requires_prompt_key(tmp_path):
    with pytest.raises(ValueError, match="prompt required"):
        H.run_harness_task(_ctx(tmp_path), {})


def test_run_harness_task_enforces_profile_required_fields(tmp_path):
    with pytest.raises(ValueError, match="model_path required"):
        H.run_harness_task(_ctx(tmp_path), {"prompt": "x"})


def test_run_harness_task_accepts_required_field_from_default_kwargs(tmp_path):
    ctx = _ctx(tmp_path, default_kwargs={"model_path": "/m"})
    result = H.run_harness_task(ctx, {"prompt": "x"})
    assert result.task_id == H.LOCAL_PROFILE.task_id


def test_run_harness_task_builds_task_and_forwards_arguments(tmp_path):
    seen = {}

    def make_driver(**kwargs):
        seen["driver_kwargs"] = kwargs
        return _Driver(**kwargs)

    ctx = _ctx(tmp_path, profile=H.MINICPM5_PROFILE,
               make_driver=make_driver, run_one=_run_one_capture(seen))
    result = H.run_harness_task(ctx, {
        "prompt": "hello", "base_url": "http://x", "model": "m",
        "max_turns": "3", "gen_max_tokens": "99",
        "checks": [{"kind": "file_exists", "path": "a"}],
        "tools": ["bash", 5], "task_id": 7, "kind": "replay",
        "replay_context": [{"role": "user", "content": "prior"}],
    })
    task = seen["task"]
    assert (task.id, task.kind) == ("7", "replay")
    assert task.prompt == "hello" and task.max_turns == 3
    assert task.checks == [{"kind": "file_exists", "path": "a"}]
    assert task.tools == ["bash", "5"]
    assert task.replay_context == [{"role": "user", "content": "prior"}]
    assert seen["driver_kwargs"]["base_url"] == "http://x"
    assert "prompt" not in seen["driver_kwargs"]
    assert seen["model_name"] == "m" and seen["runner_name"] == "minicpm5"
    assert seen["kwargs"]["gen_max_tokens"] == 99
    assert seen["kwargs"]["sandbox_root"] == ctx.root and ctx.root.is_dir()
    assert (result.task_id, result.model, result.runner) == ("7", "m", "minicpm5")


def test_run_harness_task_defaults_tools_and_uses_profile_defaults(tmp_path):
    seen = {}
    ctx = _ctx(tmp_path, run_one=_run_one_capture(seen))
    H.run_harness_task(ctx, {"prompt": "x", "model_path": "/m"})
    assert seen["task"].tools == list(H.DEFAULT_TOOLS)
    assert seen["task"].max_turns == H.LOCAL_PROFILE.default_max_turns
    assert seen["kwargs"]["gen_max_tokens"] == H.LOCAL_PROFILE.default_gen_max_tokens


@pytest.mark.parametrize("key", ["checks", "tools"])
def test_run_harness_task_rejects_non_array_checks_or_tools(tmp_path, key):
    args = {"prompt": "x", "model_path": "/m", key: "not-a-list"}
    with pytest.raises(ValueError, match="checks and tools must be arrays"):
        H.run_harness_task(_ctx(tmp_path), args)


def test_run_harness_task_rejects_unknown_kind(tmp_path):
    with pytest.raises(ValueError, match="kind must be exec or replay"):
        H.run_harness_task(_ctx(tmp_path),
                           {"prompt": "x", "model_path": "/m", "kind": "bogus"})


@pytest.mark.parametrize("key", ["max_turns", "gen_max_tokens"])
def test_run_harness_task_rejects_bad_integer_arguments(tmp_path, key):
    with pytest.raises(ValueError, match=key):
        H.run_harness_task(_ctx(tmp_path),
                           {"prompt": "x", "model_path": "/m", key: "many"})


# ── formatting and protocol helpers ─────────────────────────────────────────────
def test_format_task_result_basic_lines(tmp_path):
    result = TaskResult(task_id="t", kind="exec", model="m", runner="r",
                        completed=True, turns=3)
    assert H.format_task_result(result, _ctx(tmp_path)) == (
        "completed=True\nturns=3\nsuccess=False")


def test_format_task_result_checks_and_error_lines(tmp_path):
    result = TaskResult(task_id="t", kind="exec", model="m", runner="r",
                        checks_passed=1, checks_total=2, error="boom")
    text = H.format_task_result(result, _ctx(tmp_path))
    assert "checks=1/2" in text and "error=boom" in text


def test_format_task_result_truncates_transcript_tail(tmp_path):
    profile = replace(H.MINICPM5_PROFILE, transcript_tail=3)
    result = TaskResult(
        task_id="t", kind="exec", model="m", runner="r",
        transcript=[
            {"role": "user", "content": "old message"},
            "not a dict",
            {"role": "assistant", "detail": "from detail"},
            {"role": "assistant", "content": "line1\nline2"},
        ])
    text = H.format_task_result(result, _ctx(tmp_path, profile=profile))
    lines = text.splitlines()
    assert lines[-3:] == ["[?] ", "[assistant] from detail", "[assistant] line1 line2"]
    assert "old message" not in text


def test_format_task_result_caps_entry_text_at_300_chars(tmp_path):
    profile = replace(H.MINICPM5_PROFILE, transcript_tail=1)
    result = TaskResult(task_id="t", kind="exec", model="m", runner="r",
                        transcript=[{"role": "assistant", "content": "x" * 400}])
    text = H.format_task_result(result, _ctx(tmp_path, profile=profile))
    assert text.endswith("[assistant] " + "x" * 300)


def test_result_block_and_error_block_shapes():
    assert H.result_block("ok") == {
        "content": [{"type": "text", "text": "ok"}], "isError": False}
    assert H.result_block("bad", is_error=True)["isError"] is True
    assert H._error(7, -32601, "nope") == {
        "jsonrpc": "2.0", "id": 7,
        "error": {"code": -32601, "message": "nope"}}


def test_handle_initialize(tmp_path):
    resp = H.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"},
                            _ctx(tmp_path))
    assert resp["id"] == 1
    assert resp["result"]["protocolVersion"] == "2024-11-05"
    assert resp["result"]["capabilities"] == {"tools": {}}
    assert resp["result"]["serverInfo"] == {
        "name": H.LOCAL_PROFILE.server_name, "version": H.LOCAL_PROFILE.server_version}


def test_handle_notification_returns_none(tmp_path):
    assert H.handle_request({"method": "notifications/initialized"}, _ctx(tmp_path)) is None


def test_handle_tools_list_includes_profile_and_direct_tools(tmp_path):
    ctx = _ctx(tmp_path, profile=H.MINICPM5_PROFILE)
    resp = H.handle_request({"id": 2, "method": "tools/list"}, ctx)
    names = [tool["name"] for tool in resp["result"]["tools"]]
    assert names == ["run_task", *H.DEFAULT_TOOLS]


def test_handle_tools_call_runs_task_with_injected_runner(tmp_path):
    seen = {}

    def run_one(driver, task, model_name, runner_name, **kwargs):
        seen["prompt"] = task.prompt
        return TaskResult(task_id=task.id, kind=task.kind, model=model_name,
                          runner=runner_name, completed=True, turns=2)

    resp = H.handle_request(
        {"id": 3, "method": "tools/call",
         "params": {"name": "run_task",
                    "arguments": {"prompt": "do it", "model_path": "/m"}}},
        _ctx(tmp_path, run_one=run_one))
    assert resp["id"] == 3 and resp["result"]["isError"] is False
    assert seen["prompt"] == "do it"
    text = resp["result"]["content"][0]["text"]
    assert "completed=True" in text and "turns=2" in text


def test_handle_tools_call_executes_direct_tool_in_sandbox(tmp_path):
    ctx = _ctx(tmp_path, profile=H.MINICPM5_PROFILE)
    write = H.handle_request(
        {"id": 4, "method": "tools/call",
         "params": {"name": "write", "arguments": {"filePath": "note.txt",
                                                   "content": "hi"}}}, ctx)
    assert "wrote 2 bytes" in write["result"]["content"][0]["text"]
    assert (ctx.root / "note.txt").read_text() == "hi"
    read = H.handle_request(
        {"id": 5, "method": "tools/call",
         "params": {"name": "read", "arguments": {"filePath": "note.txt"}}}, ctx)
    assert read["result"]["content"][0]["text"] == "hi"


def test_handle_tools_call_flags_direct_tool_errors(tmp_path):
    resp = H.handle_request(
        {"id": 6, "method": "tools/call",
         "params": {"name": "read", "arguments": {"filePath": "missing.txt"}}},
        _ctx(tmp_path, profile=H.MINICPM5_PROFILE))
    assert resp["result"]["isError"] is True
    assert resp["result"]["content"][0]["text"].startswith("ERROR")


def test_handle_tools_call_unknown_tool(tmp_path):
    resp = H.handle_request(
        {"id": 7, "method": "tools/call", "params": {"name": "bogus", "arguments": {}}},
        _ctx(tmp_path))
    assert resp["error"] == {"code": -32601, "message": "unknown tool: bogus"}


def test_handle_tools_call_maps_value_error_to_invalid_params(tmp_path):
    resp = H.handle_request(
        {"id": 8, "method": "tools/call",
         "params": {"name": "run_task", "arguments": {"prompt": "x"}}}, _ctx(tmp_path))
    assert resp["error"]["code"] == -32602
    assert resp["error"]["message"] == "model_path required"


def test_handle_tools_call_maps_unexpected_error_to_internal_error(tmp_path):
    def run_one(*args, **kwargs):
        raise RuntimeError("kaboom")

    resp = H.handle_request(
        {"id": 9, "method": "tools/call",
         "params": {"name": "run_task",
                    "arguments": {"prompt": "x", "model_path": "/m"}}},
        _ctx(tmp_path, run_one=run_one))
    assert resp["error"] == {"code": -32603, "message": "kaboom"}


def test_handle_tools_call_flags_failed_checks(tmp_path):
    def run_one(driver, task, model_name, runner_name, **kwargs):
        return TaskResult(task_id=task.id, kind=task.kind, model=model_name,
                          runner=runner_name, checks_passed=1, checks_total=2)

    resp = H.handle_request(
        {"id": 10, "method": "tools/call",
         "params": {"name": "run_task",
                    "arguments": {"prompt": "x", "model_path": "/m"}}},
        _ctx(tmp_path, run_one=run_one))
    assert resp["result"]["isError"] is True
    assert "checks=1/2" in resp["result"]["content"][0]["text"]


def test_handle_unknown_method_with_and_without_id(tmp_path):
    with_id = H.handle_request({"id": 11, "method": "bogus"}, _ctx(tmp_path))
    assert with_id["error"]["code"] == -32601
    assert H.handle_request({"method": "bogus"}, _ctx(tmp_path)) is None


def test_handle_non_dict_request_returns_none(tmp_path):
    assert H.handle_request(None, _ctx(tmp_path)) is None


def test_serve_stdio_skips_invalid_lines_and_notifications(tmp_path):
    lines = [
        "",
        "not json",
        '{"jsonrpc":"2.0","method":"notifications/initialized"}',
        '{"jsonrpc":"2.0","id":1,"method":"initialize"}',
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":'
        '{"name":"run_task","arguments":{"prompt":"hi","model_path":"/m"}}}',
    ]
    stdin, stdout = io.StringIO("\n".join(lines) + "\n"), io.StringIO()
    with patch("sys.stdin", stdin), patch("sys.stdout", stdout):
        H.serve_stdio(_ctx(tmp_path))
    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert [resp["id"] for resp in responses] == [1, 2]
    assert "completed=False" in responses[1]["result"]["content"][0]["text"]


# ── context factory and CLI wiring ──────────────────────────────────────────────
def test_make_default_context_uses_registry_and_injected_fakes():
    def make_driver(**kwargs):
        return _Driver(**kwargs)

    def run_one(*args, **kwargs):
        return None

    ctx = H.make_default_context("lfm25", make_driver=make_driver, run_one=run_one,
                                 base_url="http://x")
    assert ctx.profile is H.LFM25_PROFILE
    assert ctx.make_driver is make_driver and ctx.run_one is run_one
    assert ctx.default_kwargs == {"base_url": "http://x"}


def test_make_default_context_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown harness type: bogus"):
        H.make_default_context("bogus")


def test_build_driver_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown harness type: bogus"):
        H._build_driver("bogus")


def test_build_driver_local_requires_model_path():
    with pytest.raises(ValueError, match="local harness requires model_path"):
        H._build_driver("local")


def test_build_driver_local_passes_options(monkeypatch):
    seen = {}
    monkeypatch.setattr(bench, "make_driver",
                        lambda name, **kwargs: seen.update(name=name, **kwargs) or "driver")
    assert H._build_driver("local", model_path="/m", rocm=True, variant="base") == "driver"
    assert seen == {"name": "subagent", "model_path": "/m", "rocm": True, "variant": "base"}


@pytest.mark.parametrize("kind, module, attr, expected", [
    ("minicpm5", "src.subagent_minicpm5", "make_minicpm_driver", {
        "model_path": "minicpm5-2b", "base_url": "http://127.0.0.1:38899/v1",
        "api_key": "", "temperature": 0.0}),
    ("lfm25", "src.drivers_lfm25", "LFM25Driver", {
        "base_url": "http://127.0.0.1:8095", "model": "lfm2.5-1.2b-instruct",
        "api_key": "", "temperature": 0.2}),
])
def test_build_driver_endpoint_defaults_are_hermetic(monkeypatch, kind, module, attr, expected):
    seen = {}
    monkeypatch.delenv("MINICPM5_API_KEY", raising=False)
    fake_module = types.ModuleType(module)

    def fake_constructor(**kwargs):
        seen.update(kwargs)
        return "driver"

    setattr(fake_module, attr, fake_constructor)
    monkeypatch.setitem(sys.modules, module, fake_module)
    assert H._build_driver(kind) == "driver"
    assert seen == expected


def test_build_driver_api_tools_requires_base_url():
    with pytest.raises(ValueError, match="api-tools harness requires base_url"):
        H._build_driver("api-tools")


def test_build_driver_api_tools_defaults(monkeypatch):
    seen = {}
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fake_module = types.ModuleType("src.drivers_api_tools")

    class FakeApiToolsDriver:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    fake_module.ApiToolsDriver = FakeApiToolsDriver
    monkeypatch.setitem(sys.modules, "src.drivers_api_tools", fake_module)
    H._build_driver("api-tools", base_url="http://x")
    assert seen == {"base_url": "http://x", "model": "local-model",
                    "api_key": "", "temperature": 0.0}


def test_build_driver_hermes_defaults(monkeypatch):
    seen = {}

    class FakeHermes:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(bench, "HermesDriver", FakeHermes)
    H._build_driver("hermes")
    assert seen == {"hermes_dir": "/home/scott/git/hermes-agent",
                    "python": "python3", "extra_args": None}


def test_main_builds_context_and_serves(monkeypatch):
    calls = {}
    sentinel = object()
    monkeypatch.setattr(H, "make_default_context",
                        lambda kind, **kwargs: calls.update(kind=kind, kwargs=kwargs) or sentinel)
    monkeypatch.setattr(H, "serve_stdio", lambda ctx: calls.update(ctx=ctx))
    assert H.main(["--type", "local", "--model", "/m", "--variant", "base",
                   "--rocm", "--temperature", "0.3"]) == 0
    assert calls["kind"] == "local" and calls["ctx"] is sentinel
    assert calls["kwargs"] == {"model_path": "/m", "variant": "base",
                               "rocm": True, "temperature": 0.3}


@pytest.mark.parametrize("kind, key", [("local", "model_path"), ("minicpm5", "model"),
                                       ("hermes", "model")])
def test_main_wires_model_argument_by_harness(monkeypatch, kind, key):
    seen = {}
    monkeypatch.delenv("MINICPM5_API_KEY", raising=False)
    monkeypatch.setattr(H, "make_default_context",
                        lambda _kind, **kwargs: seen.update(kwargs) or object())
    monkeypatch.setattr(H, "serve_stdio", lambda _ctx: None)
    H.main(["--type", kind, "--model", "/m"])
    assert key in seen and seen[key] == "/m"


def test_main_wires_endpoint_flags(monkeypatch):
    seen = {}
    monkeypatch.setattr(H, "make_default_context",
                        lambda _kind, **kwargs: seen.update(kwargs) or object())
    monkeypatch.setattr(H, "serve_stdio", lambda _ctx: None)
    H.main(["--type", "hermes", "--base-url", "http://x", "--api-key", "secret",
            "--hermes-dir", "/tmp/hermes"])
    assert seen == {"variant": "auto", "base_url": "http://x", "api_key": "secret",
                    "hermes_dir": "/tmp/hermes"}


def test_main_reads_minicpm5_api_key_from_env(monkeypatch):
    seen = {}
    monkeypatch.setenv("MINICPM5_API_KEY", "env-key")
    monkeypatch.setattr(H, "make_default_context",
                        lambda _kind, **kwargs: seen.update(kwargs) or object())
    monkeypatch.setattr(H, "serve_stdio", lambda _ctx: None)
    H.main(["--type", "minicpm5"])
    assert seen["api_key"] == "env-key"
