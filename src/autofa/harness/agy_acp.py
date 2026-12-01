# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Antigravity CLI (``agy``) turns over the Agent Client Protocol.

AutoFA starts ``agy acp`` with its own state directory and the terminal sandbox. The
user's MCP servers, hooks, skills and permission allowlists then do not apply, while the
sign-in still comes from the system credential store. In that configuration agy asks
this client before each tool call, so AutoFA decides what a session may do.

AutoFA's tools stay in this process. agy reaches them through a relay that it starts as
a stdio MCP server; see :mod:`autofa.harness.agy_mcp_bridge`.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import secrets
import shutil
import sys
import tempfile
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autofa.harness.agy_mcp_bridge import SOCKET_ENV, TOKEN_ENV

log = logging.getLogger(__name__)

ToolCallback = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
UpdateCallback = Callable[[dict[str, Any]], Awaitable[None]]
SessionCallback = Callable[[str], Awaitable[None]]

MCP_SERVER = "autofa"
# agy lists an MCP tool to the model as mcp_<server>_<tool>.
TOOL_PREFIX = f"mcp_{MCP_SERVER}_"
PROTOCOL_VERSION = 1
MAX_PERMISSION_CONTINUATIONS = 3
_LINE_LIMIT = 64 * 1024 * 1024
_STDERR_LIMIT_BYTES = 64 * 1024
_SOCKET_PATH_LIMIT = 100  # sun_path holds 104 bytes on macOS and 108 on Linux.
_BRIDGE = Path(__file__).with_name("agy_mcp_bridge.py")
_WORKSPACE_KINDS = {"read", "search", "edit"}

SESSION_NOTICE = (
    "This is an AutoFA session. Shell commands, web access, subagents and files outside "
    "the working directory are unavailable. Use the mcp_autofa_* tools."
)
RESTRICTED_NOTICE = (
    "This is an isolated AutoFA review. Only the mcp_autofa_* tools are available; "
    "shell commands, web access, subagents and file access are not."
)
_DENIED_CONTINUATION = (
    "A tool call was not permitted in this AutoFA session and was not run. Do not retry "
    "it. Continue the task with the mcp_autofa_* tools that are available."
)


@dataclass(frozen=True)
class AgyTurnResult:
    """One turn's outcome, with the field names the Codex transport uses."""

    thread_id: str = ""
    turn_id: str = ""
    status: str = "failed"
    text: str = ""
    error: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    error_code: str | None = None
    retryable: bool = False
    cost_usd: float | None = None
    cost_kind: str = "unknown"


class AgyAcpError(RuntimeError):
    def __init__(self, message: str, *, code: str | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def find_agy_cli(explicit: str | None = None) -> str:
    configured = explicit or os.environ.get("AUTOFA_AGY_CLI")
    candidates = [configured] if configured else ["agy", str(Path.home() / ".local/bin/agy")]
    for candidate in candidates:
        if candidate and (binary := shutil.which(str(Path(candidate).expanduser()))):
            return binary
    raise FileNotFoundError("Antigravity CLI (agy) not found")


def agy_state_dir() -> Path:
    """AutoFA-owned agy settings and conversations, apart from the user's ``~/.gemini``."""
    from autofa.config import autofa_home

    path = autofa_home() / "agy"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _restricted_workspace() -> Path:
    """An empty working directory, so an isolated review has no workspace files."""
    path = agy_state_dir() / "restricted-workspace"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _inside(root: str, candidate: object) -> bool:
    if not isinstance(candidate, str) or not candidate:
        return False
    try:
        Path(candidate).resolve().relative_to(Path(root).resolve())
    except (OSError, ValueError):
        return False
    return True


def permits(tool_call: dict[str, Any], *, cwd: str, tools: set[str], restricted: bool) -> bool:
    """Allow AutoFA's own tools and, outside reviews, file access inside the workspace."""
    name = tool_call.get("name")
    if isinstance(name, str) and name.startswith(TOOL_PREFIX):
        return name[len(TOOL_PREFIX):] in tools
    if restricted or tool_call.get("kind") not in _WORKSPACE_KINDS:
        return False
    locations = tool_call.get("locations")
    if not isinstance(locations, list) or not locations:
        return False
    return all(isinstance(item, dict) and _inside(cwd, item.get("path")) for item in locations)


def agy_tokens(raw: Any) -> dict[str, int]:
    """Canonical counts: input includes cache, output includes reasoning.

    agy reports uncached input, cache reads and writes, visible output and thoughts
    separately. Its total is authoritative for output when it covers the other counts.
    """
    if not isinstance(raw, dict):
        return {}

    def count(name: str) -> int | None:
        value = raw.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 \
            else None

    uncached, visible = count("inputTokens"), count("outputTokens")
    if uncached is None or visible is None:
        return {}
    read, written = count("cachedReadTokens") or 0, count("cachedWriteTokens") or 0
    thoughts, total = count("thoughtTokens") or 0, count("totalTokens")
    prompt = uncached + read + written
    output = visible + thoughts
    if total is not None and total - prompt >= visible:
        output = total - prompt
    result = {"input_tokens": prompt, "output_tokens": output,
              "total_tokens": prompt + output}
    if read:
        result["cache_read_input_tokens"] = read
    if written:
        result["cache_creation_input_tokens"] = written
    if thoughts:
        result["reasoning_output_tokens"] = thoughts
    return result


def _notice_error(text: str, usage: dict[str, int]) -> tuple[str, str] | None:
    """agy reports an exhausted quota as an ordinary reply that used no tokens."""
    stripped = text.strip()
    if usage or not stripped.startswith("⚠"):
        return None
    message = stripped.lstrip("⚠️ ").strip()
    code = "usageLimitExceeded" if "quota" in message.lower() else "agentNotice"
    return code, message


def _mcp_result(response: dict[str, Any]) -> dict[str, Any]:
    """Accept MCP content or the Codex content items that the judge callbacks return."""
    if "contentItems" not in response:
        return {"content": response.get("content", []),
                "isError": bool(response.get("isError", False))}
    content: list[dict[str, Any]] = []
    for item in response.get("contentItems") or []:
        if item.get("type") == "inputText":
            content.append({"type": "text", "text": item.get("text", "")})
        elif item.get("type") == "inputImage":
            header, _, data = str(item.get("imageUrl", "")).partition(",")
            mime = header.removeprefix("data:").partition(";")[0]
            if data and mime:
                content.append({"type": "image", "data": data, "mimeType": mime})
    return {"content": content, "isError": not response.get("success", True)}


def _tool_error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


class AgyToolServer:
    """Serve AutoFA's tools to the relay over a private Unix socket."""

    def __init__(
        self, tools: list[dict[str, Any]], call_tool: ToolCallback, *,
        max_tool_calls: int | None = None,
    ) -> None:
        self.tools = {tool["name"]: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError("AutoFA agy tools must have unique names")
        self.call_tool = call_tool
        self.max_tool_calls = max_tool_calls
        self.tool_calls = 0
        self.limit_exceeded = asyncio.Event()
        self._token = secrets.token_urlsafe(32)
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task[None]] = set()
        self.path = ""

    async def __aenter__(self) -> AgyToolServer:
        self._directory = tempfile.TemporaryDirectory(prefix="autofa-agy-")
        path = os.path.join(self._directory.name, "mcp.sock")
        if len(path.encode()) > _SOCKET_PATH_LIMIT:
            self._directory.cleanup()
            self._directory = tempfile.TemporaryDirectory(prefix="autofa-agy-", dir="/tmp")
            path = os.path.join(self._directory.name, "mcp.sock")
        self.path = path
        self._server = await asyncio.start_unix_server(
            self._accept, path=path, limit=_LINE_LIMIT,
        )
        os.chmod(path, 0o600)
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._server is not None:
            self._server.close()
        for task in list(self._connections):
            task.cancel()
        await asyncio.gather(*self._connections, return_exceptions=True)
        if self._server is not None:
            with suppress(Exception):
                await self._server.wait_closed()
        if self._directory is not None:
            self._directory.cleanup()

    def declaration(self) -> dict[str, Any]:
        """The stdio MCP server that agy starts for this session."""
        return {
            "name": MCP_SERVER, "command": sys.executable, "args": ["-I", str(_BRIDGE)],
            "env": [{"name": SOCKET_ENV, "value": self.path},
                    {"name": TOKEN_ENV, "value": self._token}],
        }

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        try:
            await self._serve(reader, writer)
        except (asyncio.CancelledError, ConnectionError, OSError, ValueError):
            pass
        finally:
            if task is not None:
                self._connections.discard(task)
            writer.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        offered = (await reader.readline()).rstrip(b"\n")
        if not hmac.compare_digest(offered, self._token.encode()):
            return
        lock = asyncio.Lock()
        calls: set[asyncio.Task[None]] = set()

        async def reply(request_id: Any, *, result: Any = None, error: Any = None) -> None:
            message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
            message["error" if error is not None else "result"] = (
                error if error is not None else result
            )
            async with lock:
                writer.write(json.dumps(message).encode() + b"\n")
                await writer.drain()

        async def answer(message: dict[str, Any]) -> None:
            try:
                await reply(message["id"], result=await self._result(message))
            except LookupError:
                await reply(message["id"], error={"code": -32601, "message": "Method not found"})

        try:
            while line := await reader.readline():
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(message, dict) or "id" not in message \
                        or not isinstance(message.get("method"), str):
                    continue  # Notifications need no answer.
                call = asyncio.create_task(answer(message))
                calls.add(call)
                call.add_done_callback(calls.discard)
        finally:
            for call in list(calls):
                call.cancel()
            await asyncio.gather(*calls, return_exceptions=True)

    async def _result(self, message: dict[str, Any]) -> dict[str, Any]:
        method = message["method"]
        raw = message.get("params")
        params: dict[str, Any] = raw if isinstance(raw, dict) else {}
        if method == "initialize":
            return {
                "protocolVersion": params.get("protocolVersion") or "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": MCP_SERVER, "version": "1"},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [
                {"name": name, "description": tool.get("description") or name,
                 "inputSchema": tool.get("inputSchema") or {"type": "object", "properties": {}}}
                for name, tool in self.tools.items()
            ]}
        if method != "tools/call":
            raise LookupError(method)
        name, arguments = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in self.tools:
            return _tool_error("This tool is not available in this AutoFA session.")
        if not isinstance(arguments, dict):
            return _tool_error("Tool arguments must be a JSON object.")
        self.tool_calls += 1
        if self.max_tool_calls is not None and self.tool_calls > self.max_tool_calls:
            self.limit_exceeded.set()
            return _tool_error("The tool-call budget for this AutoFA session is exhausted.")
        return _mcp_result(await self.call_tool(name, arguments))


class AgyAcpClient:
    """A JSON-lines ACP connection to one ``agy acp`` process."""

    def __init__(
        self, cli_path: str | None = None, *, cwd: str,
        on_update: UpdateCallback | None = None,
        on_permission: Callable[[dict[str, Any]], bool] | None = None,
        request_timeout_s: float = 60.0,
    ) -> None:
        self.cli_path = cli_path
        self.cwd = cwd
        self.on_update = on_update
        self.on_permission = on_permission
        self.request_timeout_s = request_timeout_s
        self.process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._stderr_reader: asyncio.Task[None] | None = None
        self._stderr = bytearray()
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._write_lock = asyncio.Lock()
        self._sequence = 0
        self._failure: AgyAcpError | None = None

    async def __aenter__(self) -> AgyAcpClient:
        binary = find_agy_cli(self.cli_path)
        self.process = await asyncio.create_subprocess_exec(
            binary, "acp", "--gemini-dir", str(agy_state_dir()), "--sandbox",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=self.cwd, limit=_LINE_LIMIT,
        )
        self._reader = asyncio.create_task(self._read_messages())
        self._stderr_reader = asyncio.create_task(self._read_stderr())
        try:
            await self.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False,
                },
                "clientInfo": {"name": "autofa", "version": "1"},
            })
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _send(self, message: dict[str, Any]) -> None:
        process = self.process
        if process is None or process.stdin is None or process.returncode is not None:
            raise self._failure or AgyAcpError(
                "Antigravity CLI is not running", code="transportClosed", retryable=True)
        async with self._write_lock:
            try:
                process.stdin.write(json.dumps(message).encode() + b"\n")
                await process.stdin.drain()
            except (ConnectionError, OSError) as exc:
                raise AgyAcpError(
                    f"Antigravity CLI connection closed: {exc}", code="transportClosed",
                    retryable=True,
                ) from exc

    async def request(
        self, method: str, params: dict[str, Any], *, timeout_s: float | None = -1.0,
    ) -> dict[str, Any]:
        """Send a request; ``timeout_s=None`` waits for a turn of any length."""
        self._sequence += 1
        request_id = self._sequence
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send({"jsonrpc": "2.0", "id": request_id, "method": method,
                              "params": params})
            limit = self.request_timeout_s if timeout_s == -1.0 else timeout_s
            try:
                async with asyncio.timeout(limit):
                    return await future
            except TimeoutError as exc:
                raise AgyAcpError(
                    f"Antigravity CLI did not answer {method} in time",
                    code="requestTimeout", retryable=True,
                ) from exc
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _read_messages(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        answers: set[asyncio.Task[None]] = set()
        try:
            while line := await self.process.stdout.readline():
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                method = message.get("method")
                if method is None:
                    self._resolve(message)
                elif "id" in message:
                    task = asyncio.create_task(self._answer(message))
                    answers.add(task)
                    task.add_done_callback(answers.discard)
                elif method == "session/update" and self.on_update is not None:
                    update = (message.get("params") or {}).get("update")
                    if isinstance(update, dict):
                        try:
                            await self.on_update(update)
                        except Exception:  # noqa: BLE001 - a display error must not end a turn
                            log.warning("agy update handler failed", exc_info=True)
        except (asyncio.CancelledError, ConnectionError, OSError, ValueError) as exc:
            if isinstance(exc, asyncio.CancelledError):
                raise
            log.debug("agy reader stopped: %s", exc)
        finally:
            for task in list(answers):
                task.cancel()
            detail = bytes(self._stderr).decode("utf-8", "replace").strip()[-800:]
            self._failure = AgyAcpError(
                "Antigravity CLI connection closed" + (f": {detail}" if detail else ""),
                code="transportClosed", retryable=True,
            )
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(self._failure)

    def _resolve(self, message: dict[str, Any]) -> None:
        future = self._pending.get(message.get("id"))  # type: ignore[arg-type]
        if future is None or future.done():
            return
        error = message.get("error")
        if error is None:
            result = message.get("result")
            future.set_result(result if isinstance(result, dict) else {})
            return
        code = error.get("code") if isinstance(error, dict) else None
        text = str(error.get("message") if isinstance(error, dict) else error)
        data = error.get("data") if isinstance(error, dict) else None
        if data:
            text += f" ({json.dumps(data)[:400]})"
        future.set_exception(AgyAcpError(text, code=str(code) if code is not None else None))

    async def _answer(self, message: dict[str, Any]) -> None:
        raw = message.get("params")
        params: dict[str, Any] = raw if isinstance(raw, dict) else {}
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        if message["method"] == "session/request_permission":
            requested = params.get("toolCall")
            tool_call: dict[str, Any] = requested if isinstance(requested, dict) else {}
            allowed = bool(self.on_permission and self.on_permission(tool_call))
            wanted = "allow" if allowed else "reject"
            options = [item for item in params.get("options") or [] if isinstance(item, dict)]
            # Decide once: a standing approval would outlive AutoFA's own check.
            choice = next((item for item in options if item.get("kind") == f"{wanted}_once"),
                          None)
            if choice is None and not allowed:
                choice = next((item for item in options
                               if str(item.get("kind", "")).startswith("reject")), None)
            reply["result"] = {"outcome": (
                {"outcome": "selected", "optionId": choice["optionId"]} if choice
                else {"outcome": "cancelled"}
            )}
        else:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        with suppress(AgyAcpError):
            await self._send(reply)

    async def _read_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        with suppress(ConnectionError, OSError, ValueError):
            while chunk := await self.process.stderr.read(4096):
                self._stderr.extend(chunk)
                del self._stderr[:-_STDERR_LIMIT_BYTES]

    async def close(self) -> None:
        process = self.process
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
            try:
                async with asyncio.timeout(5):
                    await process.wait()
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        for task in (self._reader, self._stderr_reader):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *(task for task in (self._reader, self._stderr_reader) if task is not None),
            return_exceptions=True,
        )


def _system_prompt_meta(system_prompt: str, *, restricted: bool) -> dict[str, Any]:
    notice = RESTRICTED_NOTICE if restricted else SESSION_NOTICE
    text = f"{system_prompt.rstrip()}\n\n{notice}" if system_prompt.strip() else notice
    return {"antigravity": {"systemPrompt": {"append": text}}}


async def _configure(client: AgyAcpClient, session_id: str, name: str, value: str) -> None:
    try:
        await client.request("session/set_config_option", {
            "sessionId": session_id, "configId": name, "value": value,
        })
    except AgyAcpError as exc:
        if exc.retryable:  # A timeout or a closed connection, not a rejected value.
            raise
        if name == "model":
            from autofa.harness.errors import model_access_message

            raise AgyAcpError(model_access_message("Antigravity CLI", value),
                              code="modelAccessDenied") from exc
        raise AgyAcpError(
            f"Antigravity CLI does not support reasoning effort `{value}` for this model. "
            "Choose a level listed in Settings > LLM endpoints.", code="badRequest",
        ) from exc


async def run_agy_turn(  # noqa: C901
    *,
    prompt: str,
    system_prompt: str,
    model: str,
    cwd: str,
    tools: list[dict[str, Any]],
    call_tool: ToolCallback,
    effort: str | None = None,
    cli_path: str | None = None,
    resume: str | None = None,
    on_event: UpdateCallback | None = None,
    on_thread: SessionCallback | None = None,
    restricted: bool = False,
    timeout_s: float | None = None,
    max_tool_calls: int | None = None,
    usage_role: str = "discovery",
) -> AgyTurnResult:
    """Run or resume one agy turn with AutoFA's tools served from this process.

    ``restricted`` is for evidence-only judging: the session runs in an empty working
    directory and every tool except the supplied ones is refused. Discovery may also
    read, search and edit files inside ``cwd``. agy ends a turn when a tool is refused,
    so the turn is continued with a short notice, a bounded number of times.
    Cancellation cancels the agy turn, closes the process and propagates.
    """
    from autofa.harness.usage import AgyUsage

    names = {tool["name"] for tool in tools}
    workspace = str(_restricted_workspace()) if restricted else cwd
    session_id = resume or ""
    parts: list[str] = []
    usage: dict[str, int] = {}
    denied = 0
    collecting = False
    accounting = AgyUsage(run_dir=cwd, role=usage_role, model=model, effort=effort)

    def permission(tool_call: dict[str, Any]) -> bool:
        nonlocal denied
        allowed = permits(tool_call, cwd=workspace, tools=names, restricted=restricted)
        if not allowed:
            denied += 1
        return allowed

    async def update(event: dict[str, Any]) -> None:
        if collecting and event.get("sessionUpdate") == "agent_message_chunk":
            content = event.get("content")
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                parts.append(content["text"])
        if on_event is not None:
            await on_event(event)

    def result(status: str, *, error: str | None = None, code: str | None = None,
               retryable: bool = False) -> AgyTurnResult:
        return AgyTurnResult(session_id, "", status, "".join(parts).strip(), error, usage,
                             code, retryable)

    server = AgyToolServer(tools, call_tool, max_tool_calls=max_tool_calls)
    try:
        async with server, AgyAcpClient(
            cli_path, cwd=workspace, on_update=update, on_permission=permission,
        ) as client:
            session: dict[str, Any] = {
                "cwd": workspace, "mcpServers": [server.declaration()] if tools else [],
                "_meta": _system_prompt_meta(system_prompt, restricted=restricted),
            }
            if resume:
                await client.request("session/resume", {"sessionId": resume, **session})
            else:
                created = await client.request("session/new", session)
                session_id = str(created.get("sessionId") or "")
                if not session_id:
                    raise AgyAcpError("Antigravity CLI did not return a session ID")
            accounting.session_id = session_id
            if on_thread is not None:
                await on_thread(session_id)
            if model and model != "default":
                await _configure(client, session_id, "model", model)
            if effort:
                await _configure(client, session_id, "thought_level", effort)

            async def one_prompt(text: str) -> dict[str, Any]:
                turn = asyncio.create_task(client.request(
                    "session/prompt",
                    {"sessionId": session_id, "prompt": [{"type": "text", "text": text}]},
                    timeout_s=None,
                ))
                limit = asyncio.create_task(server.limit_exceeded.wait())
                try:
                    done, _ = await asyncio.wait({turn, limit},
                                                 return_when=asyncio.FIRST_COMPLETED)
                    if turn not in done:
                        await client.notify("session/cancel", {"sessionId": session_id})
                    return await turn
                except asyncio.CancelledError:
                    with suppress(AgyAcpError):
                        await client.notify("session/cancel", {"sessionId": session_id})
                    turn.cancel()
                    raise
                finally:
                    limit.cancel()

            text = prompt
            for attempt in range(MAX_PERMISSION_CONTINUATIONS + 1):
                denied_before, collecting = denied, True
                try:
                    async with asyncio.timeout(timeout_s):
                        answer = await one_prompt(text)
                finally:
                    collecting = False
                spent = agy_tokens(answer.get("usage"))
                for key, value in spent.items():
                    usage[key] = usage.get(key, 0) + value
                accounting.turn(spent)
                if server.limit_exceeded.is_set():
                    return result("failed", error="AutoFA tool-call budget exhausted",
                                  code="toolCallLimitExceeded")
                stop = answer.get("stopReason")
                if stop == "cancelled":
                    return result("interrupted")
                if stop != "end_turn":
                    return result("failed", code=str(stop or "unknownStopReason"),
                                  error=f"Antigravity CLI stopped the turn: {stop or 'unknown'}")
                if notice := _notice_error("".join(parts), usage):
                    parts.clear()
                    return result("failed", error=notice[1], code=notice[0])
                if denied == denied_before or attempt == MAX_PERMISSION_CONTINUATIONS:
                    return result("completed")
                if parts:
                    parts.append("\n\n")
                text = _DENIED_CONTINUATION
            raise AssertionError("unreachable agy continuation state")
    except TimeoutError:
        return result("failed", error="Antigravity CLI turn timed out", code="requestTimeout",
                      retryable=True)
    except AgyAcpError as exc:
        return result("failed", error=str(exc), code=exc.code, retryable=exc.retryable)
    except FileNotFoundError as exc:
        return result("failed", error=str(exc), code="cliNotFound")


async def describe_agy_session(
    cli_path: str | None = None, *, timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Open and close a session without a prompt: its models, and proof of sign-in."""
    workspace = str(_restricted_workspace())
    async with asyncio.timeout(timeout_s):
        async with AgyAcpClient(cli_path, cwd=workspace, request_timeout_s=timeout_s) as client:
            created = await client.request("session/new", {"cwd": workspace, "mcpServers": []})
            session_id = created.get("sessionId")
            if session_id:
                with suppress(AgyAcpError):
                    await client.request("session/close", {"sessionId": session_id},
                                         timeout_s=5.0)
            return created
