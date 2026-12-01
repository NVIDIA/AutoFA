# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Antigravity CLI transport: isolation, relayed tools, permissions, limits and failures."""

import asyncio
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from autofa.config import Config, RunConfig
from autofa.core.library import FunctionLibrary
from autofa.data.parquet_store import Dataset
from autofa.harness import agy_acp, agy_mcp_bridge
from autofa.harness.agy import AgyHarness
from autofa.harness.agy_acp import AgyToolServer, agy_tokens, permits, run_agy_turn
from autofa.harness.errors import model_access_message
from autofa.mcp import runtime
from autofa.session.usage import usage_summary
from autofa.ui.activity import AgentActivity

FAKE = Path(__file__).parent / "support" / "fake_agy.py"
ECHO = {"name": "echo", "description": "Echo a number.",
        "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}}}


class FakeAgy:
    def __init__(self, root: Path) -> None:
        self.scenario, self.log = root / "scenario.json", root / "agy.log"
        self.binary = root / "bin" / "agy"
        self.binary.parent.mkdir()
        self.binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
        self.binary.chmod(0o755)
        self.script()

    def script(self, **scenario) -> None:
        self.scenario.write_text(json.dumps(scenario))

    def entries(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def received(self, method: str) -> list[dict]:
        return [entry["received"].get("params") or {} for entry in self.entries()
                if entry.get("received", {}).get("method") == method]


@pytest.fixture
def agy(tmp_path, monkeypatch):
    fake = FakeAgy(tmp_path)
    monkeypatch.setenv("AUTOFA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AUTOFA_AGY_CLI", str(fake.binary))
    monkeypatch.setenv("FAKE_AGY_SCENARIO", str(fake.scenario))
    monkeypatch.setenv("FAKE_AGY_LOG", str(fake.log))
    return fake


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    return path


def turn(workspace, *, calls=None, tools=(ECHO,), **kwargs):
    async def call_tool(name, args):
        if calls is not None:
            calls.append((name, args))
        return {"content": [{"type": "text", "text": f"echo:{args.get('n')}"}]}

    return asyncio.run(run_agy_turn(**{
        "prompt": "go", "system_prompt": "Follow the protocol.", "model": "model-a",
        "cwd": str(workspace), "tools": list(tools), "call_tool": call_tool, **kwargs,
    }))


def test_turn_relays_tools_from_an_isolated_sandboxed_session(agy, workspace, tmp_path):
    agy.script(prompts=[[{"thought": "plan"}, {"tool": "echo", "args": {"n": 5}},
                         {"say": " done"}]])
    calls, threads, updates = [], [], []

    async def on_thread(session_id):
        threads.append(session_id)

    async def on_event(update):
        updates.append((update["sessionUpdate"], update.get("status")))

    result = turn(workspace, calls=calls, effort="high", on_thread=on_thread, on_event=on_event)

    assert (result.status, result.error, result.thread_id) == ("completed", None, "session-1")
    assert result.text == "echo:5 done" and calls == [("echo", {"n": 5})]
    assert threads == ["session-1"]
    assert ("tool_call", "pending") in updates and ("tool_call_update", "completed") in updates
    # AutoFA's own state directory and the terminal sandbox keep the user's agy
    # settings, MCP servers and allowlists out of the session.
    launch = agy.entries()[0]
    assert launch["argv"] == ["acp", "--gemini-dir", str(tmp_path / "home" / "agy"), "--sandbox"]
    assert Path(launch["cwd"]).resolve() == workspace.resolve()
    created, = agy.received("session/new")
    assert [server["name"] for server in created["mcpServers"]] == ["autofa"]
    appended = created["_meta"]["antigravity"]["systemPrompt"]["append"]
    assert appended.startswith("Follow the protocol.") and agy_acp.SESSION_NOTICE in appended
    assert [(item["configId"], item["value"])
            for item in agy.received("session/set_config_option")] == [
        ("model", "model-a"), ("thought_level", "high")]
    listed = next(entry["mcp_tools"] for entry in agy.entries() if "mcp_tools" in entry)
    assert listed["result"]["tools"] == [ECHO]
    # Uncached input, cache reads and thoughts become the canonical inclusive counts.
    assert result.usage == {"input_tokens": 40, "output_tokens": 6, "total_tokens": 46,
                            "cache_read_input_tokens": 30, "reasoning_output_tokens": 2}
    assert result.cost_usd is None


def test_resume_reuses_the_conversation_and_default_model(agy, workspace):
    result = turn(workspace, resume="saved-session", model="default")
    assert result.status == "completed" and result.thread_id == "saved-session"
    resumed, = agy.received("session/resume")
    assert resumed["sessionId"] == "saved-session" and resumed["mcpServers"]
    assert not agy.received("session/new") and not agy.received("session/set_config_option")


@pytest.mark.parametrize("tool_call,restricted,allowed", [
    ({"name": "mcp_autofa_echo"}, True, True),
    ({"name": "mcp_autofa_clear_library"}, False, False),
    ({"name": "mcp_other_echo", "kind": "other"}, False, False),
    ({"name": "view_file", "kind": "read", "locations": [{"path": "{cwd}/notes.md"}]},
     False, True),
    ({"name": "view_file", "kind": "read", "locations": [{"path": "{cwd}/notes.md"}]},
     True, False),
    ({"name": "view_file", "kind": "read", "locations": [{"path": "{cwd}/../secret"}]},
     False, False),
    ({"name": "view_file", "kind": "read", "locations": [{"path": "/etc/hosts"}]}, False, False),
    ({"name": "view_file", "kind": "read", "locations": []}, False, False),
    ({"name": "write_file", "kind": "edit",
      "locations": [{"path": "{cwd}/a"}, {"path": "/tmp/b"}]}, False, False),
    ({"name": "run_command", "kind": "execute", "locations": [{"path": "{cwd}"}]}, False, False),
    ({"name": "search_web", "kind": "fetch"}, False, False),
])
def test_only_autofa_tools_and_workspace_files_are_permitted(
    tmp_path, tool_call, restricted, allowed,
):
    for location in tool_call.get("locations", []):
        location["path"] = location["path"].format(cwd=tmp_path)
    assert permits(tool_call, cwd=str(tmp_path), tools={"echo"}, restricted=restricted) is allowed


def test_refused_tool_is_not_run_and_the_turn_continues(agy, workspace):
    agy.script(prompts=[
        [{"say": "Trying a shell."}, {"builtin": "run_command", "kind": "execute"}],
        [{"tool": "echo", "args": {"n": 2}}],
    ])
    result = turn(workspace)
    assert result.status == "completed" and result.text == "Trying a shell.\n\necho:2"
    first, second = agy.received("session/prompt")
    assert first["prompt"][0]["text"] == "go"
    assert second["prompt"][0]["text"] == agy_acp._DENIED_CONTINUATION
    # The refusal is a single decision, never a standing approval.
    answers = [entry["received"]["result"]["outcome"] for entry in agy.entries()
               if str(entry.get("received", {}).get("id", "")).startswith("permission-")]
    assert answers == [{"outcome": "selected", "optionId": "deny"},
                       {"outcome": "selected", "optionId": "allow"}]
    assert result.usage["total_tokens"] == 92  # Both prompts are accounted.


def test_repeated_refusals_stop_after_bounded_continuations(agy, workspace):
    agy.script(prompts=[[{"builtin": "run_command", "kind": "execute"}]] * 10)
    result = turn(workspace)
    assert result.status == "completed" and result.text == ""
    assert len(agy.received("session/prompt")) == agy_acp.MAX_PERMISSION_CONTINUATIONS + 1


def test_restricted_review_has_no_workspace_files(agy, workspace, tmp_path):
    (workspace / "notes.md").write_text("private")
    agy.script(prompts=[
        [{"builtin": "view_file", "kind": "read", "locations": [str(workspace / "notes.md")]}],
        [{"tool": "echo", "args": {"n": 1}}],
    ])
    result = turn(workspace, restricted=True)
    assert result.text == "echo:1"
    empty = tmp_path / "home" / "agy" / "restricted-workspace"
    assert Path(agy.entries()[0]["cwd"]).resolve() == empty.resolve() and not any(empty.iterdir())
    created, = agy.received("session/new")
    assert Path(created["cwd"]).resolve() == empty.resolve()
    assert agy_acp.RESTRICTED_NOTICE in created["_meta"]["antigravity"]["systemPrompt"]["append"]


def test_unregistered_tool_is_refused_before_it_reaches_autofa(agy, workspace):
    agy.script(prompts=[[{"tool": "clear_library"}], [{"say": "stopped"}]])
    calls = []
    assert turn(workspace, calls=calls).text == "stopped" and calls == []


def test_tool_budget_ends_the_turn_without_running_extra_calls(agy, workspace):
    agy.script(prompts=[[{"tool": "echo", "args": {"n": 1}}, {"tool": "echo", "args": {"n": 2}},
                         {"wait_cancel": True}]])
    calls = []
    result = turn(workspace, calls=calls, max_tool_calls=1)
    assert (result.status, result.error_code) == ("failed", "toolCallLimitExceeded")
    assert calls == [("echo", {"n": 1})]
    assert agy.received("session/cancel") == [{"sessionId": "session-1"}]


def test_quota_notice_is_a_terminal_usage_limit_not_an_answer(agy, workspace):
    agy.script(prompts=[[{"usage": None},
                         {"say": "⚠ Individual quota reached. Resets in 100h."}]])
    result = turn(workspace)
    assert (result.status, result.error_code, result.retryable) == (
        "failed", "usageLimitExceeded", False)
    assert result.error == "Individual quota reached. Resets in 100h." and result.text == ""


def test_run_usage_records_tokens_and_keeps_unreported_prompts_unknown(agy, workspace):
    (workspace / "config.json").write_text(json.dumps({"run_id": "run", "round": 0}))
    turn(workspace, usage_role="judge")
    agy.script(prompts=[[{"usage": None}, {"say": "unmetered"}]])
    turn(workspace, usage_role="judge")
    summary = usage_summary(workspace)
    assert summary["totals"]["tokens"]["total_tokens"] == 46
    assert summary["totals"]["missing_usage_calls"] == 1
    assert summary["totals"]["known_cost_usd"] is None  # agy reports no dollars.
    assert [row["role"] for row in summary["by_role"]] == ["judge"]
    assert [row["provider"] for row in summary["by_model"]] == ["agy"]


def test_warning_in_a_metered_answer_is_ordinary_text(agy, workspace):
    agy.script(prompts=[[{"say": "⚠ The trace shows a quota error."}]])
    result = turn(workspace)
    assert result.status == "completed" and result.text.startswith("⚠")


def test_rejected_model_and_effort_are_configuration_errors(agy, workspace):
    agy.script(reject=["no-such-model", "ultra"])
    result = turn(workspace, model="no-such-model")
    assert (result.status, result.error_code, result.retryable) == (
        "failed", "modelAccessDenied", False)
    assert result.error == model_access_message("Antigravity CLI", "no-such-model")
    assert not agy.received("session/prompt")
    result = turn(workspace, effort="ultra")
    assert result.error_code == "badRequest" and "reasoning effort `ultra`" in result.error
    assert "Unknown model ID" not in result.error  # The CLI's own error body is not shown.


@pytest.mark.parametrize("steps,code,retryable", [
    ([{"exit": 3}], "transportClosed", True),
    ([{"stop": "refusal"}], "refusal", False),
    ([{"sleep": 2}], "requestTimeout", True),
])
def test_failed_turns_report_whether_a_retry_can_help(agy, workspace, steps, code, retryable):
    agy.script(prompts=[steps])
    result = turn(workspace, timeout_s=0.5 if code == "requestTimeout" else None)
    assert (result.status, result.error_code, result.retryable) == ("failed", code, retryable)
    if code == "transportClosed":
        assert "agent crashed" in result.error


def test_agent_cancellation_is_an_interrupted_turn(agy, workspace):
    agy.script(prompts=[[{"say": "partial"}, {"stop": "cancelled"}]])
    result = turn(workspace)
    assert (result.status, result.text, result.error) == ("interrupted", "partial", None)


def test_cancelling_the_caller_cancels_the_agy_turn(agy, workspace):
    agy.script(prompts=[[{"say": "working"}, {"wait_cancel": True}]])

    async def run():
        async def call_tool(name, args):
            return {"content": []}

        started = asyncio.Event()

        async def on_event(update):
            started.set()

        task = asyncio.create_task(run_agy_turn(
            prompt="go", system_prompt="", model="model-a", cwd=str(workspace), tools=[],
            call_tool=call_tool, on_event=on_event,
        ))
        await asyncio.wait_for(started.wait(), 20)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert agy.received("session/cancel") == [{"sessionId": "session-1"}]
    created, = agy.received("session/new")
    assert created["mcpServers"] == []  # No relay is declared when there are no tools.


def test_missing_cli_is_reported_without_starting_a_session(tmp_path, monkeypatch, workspace):
    monkeypatch.setenv("AUTOFA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AUTOFA_AGY_CLI", str(tmp_path / "absent-agy"))
    result = turn(workspace)
    assert (result.status, result.error_code) == ("failed", "cliNotFound")


def test_cli_lookup_prefers_explicit_then_environment_then_path(tmp_path, monkeypatch):
    def executable(name):
        path = tmp_path / name / "agy"
        path.parent.mkdir()
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
        return str(path)

    explicit, configured, on_path = executable("a"), executable("b"), executable("c")
    monkeypatch.setenv("PATH", str(Path(on_path).parent))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "nobody"))
    monkeypatch.delenv("AUTOFA_AGY_CLI", raising=False)
    assert agy_acp.find_agy_cli() == on_path
    monkeypatch.setenv("AUTOFA_AGY_CLI", configured)
    assert agy_acp.find_agy_cli() == configured
    assert agy_acp.find_agy_cli(explicit) == explicit
    monkeypatch.setenv("AUTOFA_AGY_CLI", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Antigravity CLI"):
        agy_acp.find_agy_cli()


def test_session_description_lists_models_without_a_prompt(agy):
    described = asyncio.run(agy_acp.describe_agy_session())
    assert described["sessionId"] == "session-1" and described["configOptions"]
    assert agy.received("session/close") == [{"sessionId": "session-1"}]
    assert not agy.received("session/prompt")


def test_tool_socket_rejects_a_wrong_token_and_serves_the_right_one():
    async def run():
        async def call_tool(name, args):
            return {"success": True, "contentItems": [
                {"type": "inputText", "text": "seen"},
                {"type": "inputImage", "imageUrl": "data:image/png;base64,AAAA"},
            ]}

        async def ask(token, *requests):
            reader, writer = await asyncio.open_unix_connection(server.path)
            writer.write(token.encode() + b"\n")
            for index, (method, params) in enumerate(requests):
                writer.write(json.dumps({"jsonrpc": "2.0", "id": index, "method": method,
                                         "params": params}).encode() + b"\n")
            await writer.drain()
            answers = [json.loads(line) for line in
                       [await reader.readline() for _ in requests] if line]
            writer.close()
            return answers

        async with AgyToolServer([ECHO], call_tool) as server:
            declared = server.declaration()
            token = {item["name"]: item["value"] for item in declared["env"]}[
                agy_acp.TOKEN_ENV]
            assert declared["args"][0] == "-I" and Path(declared["args"][1]).is_file()
            assert Path(server.path).stat().st_mode & 0o077 == 0
            assert await ask("wrong-token", ("tools/list", {})) == []
            called, unknown, missing = await ask(
                token, ("tools/call", {"name": "echo", "arguments": {"n": 1}}),
                ("tools/call", {"name": "other", "arguments": {}}), ("resources/list", {}))
            assert called["result"] == {"isError": False, "content": [
                {"type": "text", "text": "seen"},
                {"type": "image", "data": "AAAA", "mimeType": "image/png"},
            ]}
            assert unknown["result"]["isError"] is True
            assert missing["error"]["code"] == -32601
        assert not Path(server.path).exists()

    asyncio.run(run())


def test_duplicate_tool_names_are_rejected():
    async def call_tool(name, args):
        return {}

    with pytest.raises(ValueError, match="unique"):
        AgyToolServer([ECHO, ECHO], call_tool)


@pytest.mark.parametrize("raw,expected", [
    ({"inputTokens": 10, "outputTokens": 4, "cachedReadTokens": 30, "cachedWriteTokens": 5,
      "thoughtTokens": 2, "totalTokens": 51},
     {"input_tokens": 45, "output_tokens": 6, "total_tokens": 51,
      "cache_read_input_tokens": 30, "cache_creation_input_tokens": 5,
      "reasoning_output_tokens": 2}),
    # A total that omits the cache counts cannot define output.
    ({"inputTokens": 10, "outputTokens": 4, "cachedReadTokens": 30, "totalTokens": 14},
     {"input_tokens": 40, "output_tokens": 4, "total_tokens": 44,
      "cache_read_input_tokens": 30}),
    ({"inputTokens": 10, "outputTokens": 4}, {"input_tokens": 10, "output_tokens": 4,
                                             "total_tokens": 14}),
    ({"inputTokens": 10}, {}), ({"inputTokens": -1, "outputTokens": 4}, {}),
    ({"inputTokens": True, "outputTokens": 4}, {}), (None, {}),
])
def test_token_counts_are_canonical_or_unknown(raw, expected):
    assert agy_tokens(raw) == expected


def test_harness_turn_reaches_the_live_dataset_through_agy(agy, tmp_path, monkeypatch):
    """End to end: harness, ACP transport, the relay agy starts, and a real AutoFA tool."""
    monkeypatch.setattr("autofa.config.runs_root", lambda: tmp_path / "runs")
    monkeypatch.setattr(AgentActivity, "start", lambda self: None)
    monkeypatch.setattr(AgentActivity, "stop", lambda self, **kwargs: None)
    parquet = tmp_path / "traces.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "model_id": "evaluated-model", "benchmark": "suite", "problem_id": str(index),
        "run_idx": 0, "is_correct": index % 4 == 0, "response_text": f"answer {index}",
    } for index in range(8)]), parquet)
    run = RunConfig(run_id="agy-run", parquet_paths=[str(parquet)],
                    model_id="evaluated-model", benchmarks=["suite"])
    monkeypatch.setattr(runtime, "_RUNTIME", runtime.Runtime(
        dataset=Dataset(parquet_paths=[parquet]), library=FunctionLibrary(), run=run,
        config=Config(harness="agy", library_root=str(tmp_path / "catalog"))))
    agy.script(prompts=[[{"tool": "dataset_info"}]])

    result = asyncio.run(AgyHarness("model-a", effort="low").run_turn(
        "/discover", cwd=str(run.run_dir()), system_prompt="protocol",
        mcp_servers={"autofa": True}, show_result=False,
        allowed_tools=["mcp__autofa__dataset_info", "mcp__autofa__submit_function", "Read"],
    ))

    assert result.error is None and result.session_id == "session-1"
    info = json.loads(result.text)  # The scripted agent repeats the tool's own answer.
    assert (info["n_items"], info["n_fail"], info["n_pass"]) == (8, 6, 2)
    listed = next(entry["mcp_tools"] for entry in agy.entries() if "mcp_tools" in entry)
    assert [tool["name"] for tool in listed["result"]["tools"]] == [
        "dataset_info", "submit_function"]
    assert json.loads((run.run_dir() / "session.json").read_text()) == {
        "session_id": "session-1", "harness": "agy"}


def test_relay_reports_a_missing_or_unreachable_session(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(agy_acp.SOCKET_ENV, raising=False)
    monkeypatch.setenv(agy_acp.TOKEN_ENV, "token")
    assert agy_mcp_bridge.main() == 2
    monkeypatch.setenv(agy_acp.SOCKET_ENV, str(tmp_path / "closed.sock"))
    assert agy_mcp_bridge.main() == 1
    assert "could not reach its session" in capsys.readouterr().err
