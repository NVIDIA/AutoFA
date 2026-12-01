# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Antigravity CLI harness lifecycle: tools, retries, compaction and saved sessions."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from autofa import defaults
from autofa.harness import agy, agy_acp
from autofa.harness.claude import get_harness
from autofa.session.status_log import latest_turn_status
from autofa.ui.activity import AgentActivity


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setattr(AgentActivity, "start", lambda self: None)
    monkeypatch.setattr(AgentActivity, "stop", lambda self, **kwargs: None)
    h = agy.AgyHarness.__new__(agy.AgyHarness)
    h.model, h.cli_path, h.effort = "model-a", "/test/agy", "high"
    return h


@pytest.fixture
def sleeps(monkeypatch):
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(agy.asyncio, "sleep", sleep)
    return delays


def answer(**kwargs):
    return SimpleNamespace(**{
        "thread_id": "session-1", "status": "completed", "text": "Finished", "error": None,
        "error_code": None, "retryable": False, **kwargs,
    })


def fake_transport(monkeypatch, fn):
    monkeypatch.setattr(agy_acp, "run_agy_turn", fn)


def test_constructor_uses_agy_sign_in_and_effort_only(monkeypatch):
    monkeypatch.setattr(agy, "find_agy_cli", lambda path: path or "/bin/agy")
    monkeypatch.setattr("autofa.harness.claude.ensure_claude_auth", lambda **kw: pytest.fail())
    h = get_harness("agy", "any-model", effort="xhigh")
    assert isinstance(h, agy.AgyHarness) and h.name == "agy"
    assert h.model == "any-model" and h.cli_path == "/bin/agy" and h.effort == "xhigh"
    assert agy.AgyHarness("any-model").effort is None
    assert agy.AgyHarness().model == defaults.harness_default("agy", "model")
    with pytest.raises(ValueError, match="Effort"):
        agy.AgyHarness("any-model", thinking="adaptive")


def test_turn_persists_session_before_tools_and_runs_same_runtime(tmp_path, monkeypatch, harness):
    invoked = []

    async def invoke(name, args, **kwargs):
        invoked.append((name, args))
        return {"content": [{"type": "text", "text": '{"ok":true,"n":5}'}]}

    monkeypatch.setattr(agy, "invoke_tool", invoke)

    async def run(**kwargs):
        assert kwargs["model"] == "model-a"
        assert kwargs["effort"] == "high" and kwargs["cli_path"] == "/test/agy"
        assert kwargs["system_prompt"] == "system instructions" and kwargs["resume"] is None
        assert latest_turn_status(tmp_path)["status"] == "started"
        await kwargs["on_thread"]("session-1")
        assert json.loads((tmp_path / "session.json").read_text()) == {
            "session_id": "session-1", "harness": "agy",
        }
        tool, = kwargs["tools"]
        assert tool["name"] == "dataset_info" and tool["inputSchema"]["type"] == "object"
        assert set(tool) == {"name", "description", "inputSchema"}
        result = await kwargs["call_tool"]("dataset_info", {})
        assert result["content"][0]["type"] == "text"
        return answer()

    fake_transport(monkeypatch, run)
    result = asyncio.run(harness.run_turn(
        "/discover", cwd=str(tmp_path), system_prompt="system instructions",
        mcp_servers={"autofa": True}, allowed_tools=["mcp__autofa__dataset_info", "Read"],
        show_result=False,
    ))
    assert invoked == [("dataset_info", {})]
    assert result.text == "Finished" and result.error is None
    assert result.session_id == "session-1"
    assert latest_turn_status(tmp_path)["status"] == "finished"
    assert json.loads((tmp_path / "turn.json").read_text())["state"] == "finished"


def test_without_autofa_server_no_tools_are_exposed(tmp_path, monkeypatch, harness):
    async def run(**kwargs):
        assert kwargs["tools"] == []
        return answer()

    fake_transport(monkeypatch, run)
    result = asyncio.run(harness.run_turn(
        "hello", cwd=str(tmp_path), system_prompt="test", show_result=False,
    ))
    assert result.error is None


def test_retry_resumes_session_and_preserves_original_work(tmp_path, monkeypatch, harness, sleeps):
    calls = []

    async def run(**kwargs):
        calls.append(kwargs)
        await kwargs["on_thread"]("session-1")
        if len(calls) == 1:
            return answer(status="failed", error="Antigravity CLI connection closed",
                          error_code="transportClosed", retryable=True)
        assert kwargs["resume"] == "session-1"
        assert "do not repeat completed work" in kwargs["prompt"]
        assert "Original request for this turn:\nDiscover 8 rounds" in kwargs["prompt"]
        return answer(text="Recovered")

    fake_transport(monkeypatch, run)
    result = asyncio.run(harness.run_turn(
        "Discover 8 rounds", cwd=str(tmp_path), system_prompt="system", show_result=False,
    ))
    assert result.text == "Recovered" and len(calls) == 2 and sleeps == [5]


@pytest.mark.parametrize("code,error", [
    ("usageLimitExceeded", "Individual quota reached. Resets in 100h."),
    ("modelAccessDenied", "Antigravity CLI cannot use model 'x'"),
    ("cliNotFound", "Antigravity CLI (agy) not found"),
])
def test_quota_and_configuration_failures_never_retry(tmp_path, monkeypatch, harness, code, error):
    calls = []

    async def run(**kwargs):
        calls.append(kwargs)
        await kwargs["on_thread"]("saved-session")
        # A transport may mark a failure retryable; the shared policy still decides.
        return answer(thread_id="saved-session", status="failed", error=error, error_code=code,
                      retryable=code == "usageLimitExceeded")

    async def sleep(_):
        pytest.fail("A terminal failure must not be retried")

    fake_transport(monkeypatch, run)
    monkeypatch.setattr(agy.asyncio, "sleep", sleep)
    result = asyncio.run(harness.run_turn("Discover", cwd=str(tmp_path), system_prompt="test"))
    assert len(calls) == 1 and result.error == error and not result.retryable
    assert result.session_id == "saved-session"
    assert latest_turn_status(tmp_path)["status"] == "failed"


def test_cancellation_keeps_the_saved_session(tmp_path, monkeypatch, harness):
    async def run(**kwargs):
        await kwargs["on_thread"]("saved-session")
        raise asyncio.CancelledError

    fake_transport(monkeypatch, run)
    result = asyncio.run(harness.run_turn("Discover", cwd=str(tmp_path), system_prompt="test"))
    assert result.stopped is True and result.session_id == "saved-session"
    assert latest_turn_status(tmp_path)["status"] == "interrupted"
    assert json.loads((tmp_path / "turn.json").read_text())["state"] == "interrupted"


def test_interrupted_and_unconfirmed_turns_are_not_successes(tmp_path, monkeypatch, harness):
    outcomes = iter([answer(status="interrupted"), answer(status="inProgress")])

    async def run(**kwargs):
        return next(outcomes)

    fake_transport(monkeypatch, run)
    stopped = asyncio.run(harness.run_turn("Discover", cwd=str(tmp_path), system_prompt="t"))
    assert stopped.stopped and stopped.error is None
    result = asyncio.run(harness.run_turn("Discover", cwd=str(tmp_path), system_prompt="t"))
    assert result.error == "Antigravity CLI turn ended without confirmed normal completion"


def test_context_limit_compacts_and_retries_same_session(tmp_path, monkeypatch, harness):
    calls = []

    async def run(**kwargs):
        calls.append(kwargs)
        if kwargs["prompt"] == "/compact":
            assert kwargs["resume"] == "retained" and kwargs["tools"] == []
            return answer(thread_id="retained", text="")
        if len(calls) == 1:
            await kwargs["on_thread"]("retained")
            return answer(thread_id="retained", status="failed",
                          error="context window exceeded", error_code="contextWindowExceeded")
        assert kwargs["resume"] == "retained"
        assert "Original request for this turn:\nContinue the scope" in kwargs["prompt"]
        return answer(thread_id="retained")

    monkeypatch.setattr("autofa.session.recovery.context_recovery_prompt",
                        lambda *args, **kwargs: pytest.fail("Must not replace the conversation"))
    fake_transport(monkeypatch, run)
    result = asyncio.run(harness.run_turn(
        "Continue the scope", cwd=str(tmp_path), system_prompt="test", show_result=False,
    ))
    assert result.error is None and result.session_id == "retained"
    assert [call["prompt"] == "/compact" for call in calls] == [False, True, False]


def test_failed_compaction_recovers_saved_work_in_a_fresh_session(tmp_path, monkeypatch, harness):
    calls = []

    async def run(**kwargs):
        calls.append(kwargs)
        if kwargs["prompt"] == "/compact":
            return answer(thread_id="full", status="failed", error="could not compact")
        if kwargs["resume"] == "full":
            return answer(thread_id="full", status="failed", error="context window exceeded",
                          error_code="contextWindowExceeded")
        assert kwargs["resume"] is None and "Antigravity CLI" in kwargs["prompt"]
        await kwargs["on_thread"]("fresh")
        return answer(thread_id="fresh")

    fake_transport(monkeypatch, run)
    result = asyncio.run(harness.run_turn(
        "Continue", cwd=str(tmp_path), system_prompt="test", resume="full", show_result=False,
    ))
    assert result.error is None and result.session_id == "fresh"
    assert json.loads((tmp_path / "session.json").read_text())["session_id"] == "fresh"


def test_explicit_compact_needs_a_session_and_takes_no_instructions(
    tmp_path, monkeypatch, harness,
):
    async def forbidden(**kwargs):
        pytest.fail("An invalid compaction request must not start inference")

    fake_transport(monkeypatch, forbidden)
    missing = asyncio.run(harness.run_turn("/compact", cwd=str(tmp_path), system_prompt="t"))
    assert "No Antigravity CLI conversation" in missing.error
    extra = asyncio.run(harness.run_turn(
        "/compact keep the tables", cwd=str(tmp_path), system_prompt="t", resume="session-1"))
    assert "without additional instructions" in extra.error and extra.session_id == "session-1"

    async def run(**kwargs):
        assert kwargs["prompt"] == "/compact" and kwargs["resume"] == "session-1"
        return answer(text="")

    fake_transport(monkeypatch, run)
    done = asyncio.run(harness.run_turn(
        "/compact", cwd=str(tmp_path), system_prompt="t", resume="session-1",
        show_result=False))
    assert done.error is None and done.session_id == "session-1"


@pytest.mark.parametrize("update,expected", [
    ({"sessionUpdate": "tool_call", "toolCallId": "1", "name": "mcp_autofa_dataset_info",
      "rawInput": {"limit": 2}},
     ("item/started", {"item": {"type": "mcpToolCall", "id": "1", "tool": "dataset_info",
                                "arguments": {"limit": 2}}})),
    ({"sessionUpdate": "tool_call_update", "toolCallId": "1", "status": "completed",
      "name": "view_file", "kind": "read"},
     ("item/completed", {"item": {"type": "mcpToolCall", "id": "1", "tool": "Read",
                                  "arguments": None}})),
    ({"sessionUpdate": "tool_call_update", "toolCallId": "1", "status": "in_progress",
      "name": "view_file", "kind": "read"}, None),
    ({"sessionUpdate": "agent_thought_chunk"}, ("item/started", {"item": {"type": "reasoning"}})),
    ({"sessionUpdate": "agent_message_chunk"}, None),
    ({"sessionUpdate": "usage_update"}, None),
])
def test_session_updates_drive_the_activity_display(update, expected):
    assert agy.activity_event(update) == expected
