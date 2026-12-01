# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A scripted stand-in for ``agy acp``: it speaks ACP and starts the declared MCP server.

``FAKE_AGY_SCENARIO`` names a JSON file. ``prompts`` lists, for each prompt in order, the
steps the agent takes; ``reject`` lists configuration values it refuses. Every message it
receives, and its command line, goes to ``FAKE_AGY_LOG`` as JSON lines.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

SESSION = {
    "models": {"availableModels": [
        {"modelId": "model-a-low"}, {"modelId": "model-a-high"}, {"modelId": "model-b-medium"},
    ]},
    "configOptions": [
        {"id": "model", "options": [
            {"value": "model-a", "name": "Model A"}, {"value": "model-b", "name": "Model B"},
            {"value": "model-c", "name": ""},
        ]},
        {"id": "thought_level", "options": [
            {"value": "low"}, {"value": "medium"}, {"value": "high"},
        ]},
    ],
}
USAGE = {"inputTokens": 10, "outputTokens": 4, "cachedReadTokens": 30, "thoughtTokens": 2,
         "totalTokens": 46}
PERMISSION_OPTIONS = [
    {"optionId": "always", "kind": "allow_always"}, {"optionId": "allow", "kind": "allow_once"},
    {"optionId": "deny", "kind": "reject_once"},
]


class Agent:
    def __init__(self) -> None:
        with open(os.environ["FAKE_AGY_SCENARIO"], encoding="utf-8") as stream:
            self.scenario = json.load(stream)
        self.log = open(os.environ["FAKE_AGY_LOG"], "a", encoding="utf-8")
        self.record({"argv": sys.argv[1:], "cwd": os.getcwd()})
        self.session: dict = {}
        self.mcp: subprocess.Popen | None = None
        self.prompts = 0
        self.requests = 0
        self.cancelled = False

    def record(self, value: dict) -> None:
        self.log.write(json.dumps(value) + "\n")
        self.log.flush()

    def send(self, message: dict) -> None:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        sys.stdout.flush()

    def read(self) -> dict:
        line = sys.stdin.readline()
        if not line:
            raise SystemExit(0)
        message = json.loads(line)
        self.record({"received": message})
        if message.get("method") == "session/cancel":
            self.cancelled = True
        return message

    def update(self, **update) -> None:
        self.send({"method": "session/update",
                   "params": {"sessionId": "session-1", "update": update}})

    def say(self, text: str) -> None:
        self.update(sessionUpdate="agent_message_chunk", content={"type": "text", "text": text})

    def permitted(self, tool_call: dict) -> bool:
        self.requests += 1
        request_id = f"permission-{self.requests}"
        self.send({"id": request_id, "method": "session/request_permission",
                   "params": {"sessionId": "session-1", "toolCall": tool_call,
                              "options": PERMISSION_OPTIONS}})
        while True:
            message = self.read()
            if message.get("id") == request_id and "method" not in message:
                outcome = message["result"]["outcome"]
                return outcome.get("optionId") in {"allow", "always"}

    def call_mcp(self, name: str, arguments: dict) -> dict:
        if self.mcp is None:
            declared = self.session["mcpServers"][0]
            env = {**os.environ, **{item["name"]: item["value"] for item in declared["env"]}}
            self.mcp = subprocess.Popen(
                [declared["command"], *declared["args"]], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env,
            )
            self.record({"mcp_initialize": self.mcp_request("initialize", {})})
            self.record({"mcp_tools": self.mcp_request("tools/list", {})})
        return self.mcp_request("tools/call", {"name": name, "arguments": arguments})

    def mcp_request(self, method: str, params: dict) -> dict:
        assert self.mcp is not None and self.mcp.stdin and self.mcp.stdout
        self.mcp.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                                         "params": params}) + "\n")
        self.mcp.stdin.flush()
        return json.loads(self.mcp.stdout.readline())

    def prompt(self) -> dict:
        prompts = self.scenario.get("prompts") or []
        steps = prompts[self.prompts] if self.prompts < len(prompts) else [{"say": "ok"}]
        self.prompts += 1
        usage: dict | None = USAGE
        for step in steps:
            if "say" in step:
                self.say(step["say"])
            elif "thought" in step:
                self.update(sessionUpdate="agent_thought_chunk",
                            content={"type": "text", "text": step["thought"]})
            elif "tool" in step or "builtin" in step:
                mcp = "tool" in step
                call = {"toolCallId": f"call-{self.requests + 1}", "status": "pending",
                        "name": f"mcp_autofa_{step['tool']}" if mcp else step["builtin"],
                        "kind": step.get("kind", "other"), "rawInput": step.get("args", {}),
                        "locations": [{"path": path} for path in step.get("locations", [])]}
                self.update(sessionUpdate="tool_call", **call)
                if not self.permitted(call):
                    self.update(sessionUpdate="tool_call_update", **{**call, "status": "failed"})
                    break  # agy ends the turn when the client refuses a tool.
                if mcp:
                    answer = self.call_mcp(step["tool"], step.get("args", {}))
                    self.record({"mcp_answer": answer})
                    content = answer.get("result", {}).get("content") or [{}]
                    self.say(content[0].get("text", json.dumps(answer.get("error"))))
                else:
                    self.say(f"ran {step['builtin']}")
                self.update(sessionUpdate="tool_call_update", **{**call, "status": "completed"})
            elif "wait_cancel" in step:
                while not self.cancelled:
                    self.read()
                return {"stopReason": "cancelled"}
            elif "sleep" in step:
                time.sleep(step["sleep"])
            elif "exit" in step:
                sys.stderr.write("agent crashed\n")
                raise SystemExit(step["exit"])
            elif "stop" in step:
                return {"stopReason": step["stop"], "usage": usage}
            elif "usage" in step:
                usage = step["usage"]
        return {"stopReason": "end_turn", **({"usage": usage} if usage else {})}

    def answer(self, message: dict) -> dict:
        method, params = message["method"], message.get("params") or {}
        if method == "initialize":
            return {"result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}}
        if method in {"session/new", "session/resume"}:
            if self.scenario.get("signed_out"):
                return {"error": {"code": -32000, "message": "Authentication required"}}
            if method == "session/resume" and params.get("sessionId") in self.scenario.get(
                    "unknown_sessions", []):
                return {"error": {"code": -32602, "message": "Unknown session"}}
            self.session = params
            return {"result": {"sessionId": "session-1", **self.scenario.get("session", SESSION)}
                    if method == "session/new" else {}}
        if method == "session/set_config_option":
            if params.get("value") in self.scenario.get("reject", []):
                return {"error": {"code": -32602,
                                  "message": f"Unknown model ID: {params.get('value')}"}}
            return {"result": {}}
        if method == "session/prompt":
            return {"result": self.prompt()}
        if method == "session/close":
            return {"result": {}}
        return {"error": {"code": -32601, "message": "Method not found"}}

    def run(self) -> None:
        # The client closes stdin before it terminates this process. Leaving on end of
        # input keeps the log complete and stops the relay too.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            while True:
                message = self.read()
                if "method" in message and "id" in message:
                    self.send({"id": message["id"], **self.answer(message)})
        finally:
            if self.mcp is not None:
                self.mcp.terminate()


if __name__ == "__main__":
    Agent().run()
