# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoFA discovery through the installed Antigravity CLI (``agy``) and its sign-in."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from autofa.harness.agy_acp import TOOL_PREFIX, find_agy_cli
from autofa.harness.claude import TurnResult
from autofa.harness.codex import CodexHarness
from autofa.mcp.server import codex_tool_specs, invoke_tool
from autofa.session.recovery import drain_discovery_tools
from autofa.ui.activity import AgentActivity
from autofa.ui.theme import GREEN

log = logging.getLogger(__name__)
console = Console()

# ACP tool kinds, under the names the activity display already counts for other harnesses.
_BUILTIN_TOOLS = {"execute": "Bash", "edit": "Edit", "read": "Read", "search": "Grep",
                  "fetch": "web search"}


def activity_event(update: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Describe an ACP session update as the item event that the activity display tracks."""
    kind = update.get("sessionUpdate")
    if kind == "agent_thought_chunk":
        return "item/started", {"item": {"type": "reasoning"}}
    if kind not in {"tool_call", "tool_call_update"}:
        return None
    name = str(update.get("name") or "")
    tool = (name.removeprefix(TOOL_PREFIX) if name.startswith(TOOL_PREFIX)
            else _BUILTIN_TOOLS.get(str(update.get("kind")), name or "tool"))
    item = {"type": "mcpToolCall", "id": update.get("toolCallId"), "tool": tool,
            "arguments": update.get("rawInput")}
    if kind == "tool_call":
        return "item/started", {"item": item}
    if update.get("status") in {"completed", "failed"}:
        return "item/completed", {"item": item}
    return None


class AgyHarness(CodexHarness):
    """Keep AutoFA tools in process while agy owns its persistent conversation.

    Turn recovery and the interactive session are the Codex harness's. This class supplies
    the agy transport and compaction; agy has no capacity model fallback.
    """

    name = "agy"
    label = "Antigravity CLI"
    sign_in = "Antigravity CLI sign-in"

    def __init__(
        self, model: str | None = None, cli_path: str | None = None, *,
        thinking: str | None = None, effort: str | None = None,
        thinking_budget_tokens: int | None = None,
    ) -> None:
        from autofa.defaults import default_value, harness_default

        if thinking is None:
            thinking = harness_default("agy", "thinking")
        if effort is None:
            effort = harness_default("agy", "effort")
        if thinking != "default":
            raise ValueError(
                "Antigravity CLI controls thinking with Effort; set thinking='default'.")
        if not isinstance(effort, str) or not effort.strip():
            raise ValueError("Antigravity CLI effort must be a nonempty string or 'default'.")
        self.model = model or str(harness_default("agy", "model"))
        self.cli_path = find_agy_cli(cli_path or default_value("agy_cli") or None)
        self.effort = None if effort == "default" else effort

    def _restore_discovery_model(self, directory: Path, session_id: str | None) -> None:
        self._active_model, self._active_effort = self.model, self.effort

    async def _fallback_discovery_model(self, directory: Path, session_id: str | None) -> bool:
        return False

    @drain_discovery_tools
    async def compact_session(
        self, *, cwd: str, system_prompt: str,
        mcp_servers: dict[str, Any] | None = None, allowed_tools: list[str] | None = None,
        resume: str | None = None, instructions: str = "", show_result: bool = True,
    ) -> TurnResult:
        """Run agy's own /compact in the existing conversation, keeping saved turn intent."""
        if not resume:
            return TurnResult(
                session_id=None,
                error="No Antigravity CLI conversation to compact yet. Start a turn first.")
        if instructions.strip():
            return TurnResult(
                session_id=resume,
                error="Antigravity CLI supports /compact without additional instructions.")
        from autofa.harness.agy_acp import run_agy_turn
        from autofa.session.recovery import discovery_failure_kind
        from autofa.session.status_log import append_status

        async def no_tools(name: str, args: dict[str, Any]) -> dict[str, Any]:
            return {"content": [{"type": "text", "text": "No tools are available."}],
                    "isError": True}

        if show_result:
            console.print("[dim]Compacting Antigravity CLI conversation…[/dim]")
        try:
            result = await run_agy_turn(
                prompt="/compact", system_prompt=system_prompt, model=self.model, cwd=cwd,
                tools=[], call_tool=no_tools, effort=self.effort, cli_path=self.cli_path,
                resume=resume,
            )
        except (KeyboardInterrupt, asyncio.CancelledError):
            return TurnResult(session_id=resume, stopped=True)
        if result.status == "interrupted":
            return TurnResult(session_id=resume, stopped=True)
        if result.error or result.status != "completed":
            # A quota or configuration failure stays terminal. Any other failure leaves
            # the conversation as it was, so saved work can move to a fresh one.
            terminal = discovery_failure_kind(result.error, result.error_code) == "terminal"
            return TurnResult(
                session_id=resume,
                error=f"Antigravity CLI compaction failed: {result.error or result.status}. "
                      "The existing conversation and saved work are retained. "
                      "Retry /compact before continuing.",
                error_code=result.error_code if terminal else "compactionUnconfirmed",
                retryable=not terminal,
            )
        try:
            append_status(Path(cwd), "Antigravity CLI compacted the existing conversation",
                          source="harness",
                          context={"recovery": "native_compaction", "session_id": resume})
        except OSError:
            log.warning("Could not persist compaction status", exc_info=True)
        if show_result:
            console.print("[dim]Conversation compacted; the same session is retained.[/dim]")
        return TurnResult(session_id=resume, text="Antigravity CLI conversation compacted.")

    @drain_discovery_tools
    async def _run_turn_once(
        self, prompt: str, *, cwd: str, system_prompt: str,
        mcp_servers: dict[str, Any] | None = None,
        allowed_tools: list[str] | None = None, resume: str | None = None,
        show_result: bool = True, activity_hint: str | None = None,
    ) -> TurnResult:
        from autofa.estimates import LiveRuntimeEstimate
        from autofa.harness.agy_acp import run_agy_turn
        from autofa.session.status_log import (
            bind_activity_listener,
            clear_status_listener,
            record_turn_status,
        )
        from autofa.util.transient import transient_message

        directory = Path(cwd)
        session_id = resume
        # The tools execute here, with the active dataset/library runtime; agy reaches
        # them through the relay it starts for this session.
        specs = codex_tool_specs(allowed_tools) if (mcp_servers or {}).get("autofa") else []
        tools = [{key: spec[key] for key in ("name", "description", "inputSchema")}
                 for spec in specs]
        activity = AgentActivity(console, label=f"Antigravity CLI running · {self.model}")
        estimate = LiveRuntimeEstimate(directory)
        activity.runtime_hint = estimate
        activity.runtime_elapsed = estimate.elapsed_seconds
        if activity_hint:
            activity.hint = activity_hint
        activity.start()
        bind_activity_listener(activity)
        record_turn_status(directory, "started")
        status = "incomplete"
        display_text: str | None = None
        display_error: str | None = None
        work_seen = False

        async def on_thread(thread_id: str) -> None:
            nonlocal session_id
            session_id = thread_id
            _save_session_id(directory, thread_id)
            activity.set_phase("connected to Antigravity CLI")

        async def on_event(update: dict[str, Any]) -> None:
            nonlocal work_seen
            if event := activity_event(update):
                work_seen = True
                activity.on_codex_event(*event)

        async def call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            activity.update_tool_arguments(name, args)
            return await invoke_tool(name, args)

        try:
            try:
                result = await run_agy_turn(
                    prompt=prompt, system_prompt=system_prompt, model=self.model, cwd=cwd,
                    tools=tools, call_tool=call_tool, effort=self.effort,
                    cli_path=self.cli_path, resume=resume, on_event=on_event,
                    on_thread=on_thread,
                )
                session_id = result.thread_id or session_id
                if session_id:
                    _save_session_id(directory, session_id)
                text = display_text = result.text or None
                if result.status == "interrupted":
                    status = "interrupted"
                    return TurnResult(session_id=session_id, text=text, stopped=True)
                error = result.error
                if result.status != "completed" and not error:
                    error = "Antigravity CLI turn ended without confirmed normal completion"
                if error:
                    status = "failed"
                    display_error = error
                    return TurnResult(
                        session_id=session_id, text=text, error=error,
                        retryable=result.retryable and bool(session_id or not work_seen),
                        error_code=result.error_code,
                    )
                status = "finished"
                return TurnResult(session_id=session_id, text=text)
            except (KeyboardInterrupt, asyncio.CancelledError):
                status = "interrupted"
                return TurnResult(session_id=session_id, stopped=True)
            except Exception as exc:
                status = "failed"
                display_error = str(exc).strip() or type(exc).__name__
                log.exception("Antigravity CLI session error")
                return TurnResult(
                    session_id=session_id, error=display_error,
                    retryable=transient_message(display_error)
                    and bool(session_id or not work_seen),
                    error_code=getattr(exc, "code", None),
                )
        finally:
            activity.stop(final="stopped" if status == "interrupted" else
                          "done" if status == "finished" else "error")
            record_turn_status(directory, status)
            clear_status_listener()
            if display_error:
                console.print("[yellow]Antigravity CLI turn ended with error:[/yellow] "
                              f"{display_error}")
            if show_result and display_text and status != "interrupted":
                console.print(Panel(Markdown(display_text), title="agent",
                                    border_style=GREEN if status == "finished" else "yellow"))


def _save_session_id(run_dir: Path, session_id: str | None) -> None:
    from autofa.util.atomic import atomic_write_json

    try:
        atomic_write_json(run_dir / "session.json", {
            "session_id": session_id, "harness": "agy",
        })
    except OSError:
        log.warning("Could not persist Antigravity CLI session ID", exc_info=True)
