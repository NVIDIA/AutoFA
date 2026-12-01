# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Antigravity CLI as a configured harness: settings, model catalog, sign-in and workspace."""

import asyncio

import pytest

from autofa import defaults
from autofa.config import Config
from autofa.harness import agy_acp, model_catalog, settings
from autofa.metrics import judge_backend
from autofa.session.prompts import write_session_workspace


def test_settings_accept_agy_for_discovery_and_an_automatic_judge():
    profile = defaults.default_value("harness_defaults")["agy"]
    cfg = Config(harness="agy", model=profile["model"], effort="high", agy_cli="/opt/agy")
    settings.validate_harness_settings(cfg)
    judge = settings.behavior_judge_settings(cfg)
    assert (judge["harness"], judge["cli_path"]) == ("agy", "/opt/agy")
    assert judge["model"] == profile["behavior_judge_model"]
    # Effort is agy's only reasoning control, whatever thinking mode a Claude profile saved.
    assert settings.behavior_judge_settings(
        Config(harness="agy", behavior_judge_thinking="enabled"))["thinking"] == "default"
    settings.validate_harness_settings(Config(harness="codex", behavior_judge_harness="agy"))
    with pytest.raises(ValueError, match="claude, codex or agy"):
        settings.validate_harness_settings(Config(harness="gemini"))


@pytest.mark.parametrize("judge", [False, True])
def test_harness_switch_keeps_claude_models_that_agy_also_serves(judge):
    def default(harness):
        return defaults.harness_default(harness, "behavior_judge_model" if judge else "model")

    # agy offers Claude models under Claude Code's IDs; a GPT default cannot run there.
    assert settings.harness_model("agy", default("claude"), judge=judge) == default("claude")
    assert settings.harness_model("agy", default("codex"), judge=judge) == default("agy")
    assert settings.harness_model("claude", default("agy"), judge=judge) == default("claude")
    assert settings.harness_model("codex", default("claude"), judge=judge) == default("codex")
    assert settings.harness_model("agy", "custom-deployment", judge=judge) == "custom-deployment"


def test_agy_judge_records_its_own_backend_and_effort_only_reasoning():
    assert judge_backend.backend_name("agy") == "agy_acp"
    assert judge_backend.judge_reasoning_metadata(harness="agy", effort="default") == {
        "judge_harness": "agy", "judge_effort": None, "judge_thinking": None}
    assert judge_backend.judge_reasoning_arguments(
        harness="agy", effort="high", thinking="enabled") == {"effort": "high"}


def test_catalog_lists_selectors_with_their_own_effort_levels():
    catalog = model_catalog._parse_agy_catalog({
        "models": {"availableModels": [
            {"modelId": "model-a-low"}, {"modelId": "model-a-high"},
            {"modelId": "model-b-medium"}, {"modelId": 7}, "malformed",
        ]},
        "configOptions": [
            {"id": "mode", "options": [{"value": "plan"}]},
            {"id": "model", "options": [
                {"value": "model-a", "name": "Model A"}, {"value": "model-b", "name": ""},
                {"value": "model-c"}, {"value": "model-a"}, {"value": ""}, "malformed",
            ]},
            {"id": "thought_level", "options": [
                {"value": "low"}, {"value": "medium"}, {"value": "high"}]},
        ],
    })
    assert catalog.error is None
    assert [(m.value, m.display_name, m.effort_levels, m.supports_effort)
            for m in catalog.models] == [
        ("model-a", "Model A", ("low", "high"), True),
        ("model-b", "model-b", ("medium",), True),
        ("model-c", "model-c", (), False),
    ]
    for malformed in ({}, None, {"configOptions": [{"id": "model", "options": []}]}):
        assert "no available models" in model_catalog._parse_agy_catalog(malformed).error


@pytest.mark.parametrize("failure,message", [
    (TimeoutError(), "timed out"),
    (FileNotFoundError("private path"), "was not found"),
    (agy_acp.AgyAcpError("account detail"), "Check its sign-in"),
])
def test_catalog_failures_are_reported_without_cli_details(monkeypatch, failure, message):
    async def describe(cli_path=None, *, timeout_s):
        raise failure

    monkeypatch.setattr(agy_acp, "describe_agy_session", describe)
    catalog = asyncio.run(model_catalog.load_model_catalog_async(harness="agy"))
    assert not catalog.models and message in catalog.error
    assert "private" not in catalog.error and "account" not in catalog.error


@pytest.mark.parametrize("failure,problem", [
    (None, None),
    (agy_acp.AgyAcpError("Authentication required for a@example.test", code="-32000"),
     "not signed in"),
    (agy_acp.AgyAcpError("unsupported flag"), "could not verify authentication"),
    (TimeoutError(), "authentication check timed out"),
    (OSError("private diagnostic"), "could not run authentication check"),
])
def test_sign_in_check_opens_a_session_without_exposing_cli_output(monkeypatch, failure, problem):
    async def describe(cli_path=None, *, timeout_s):
        assert cli_path == "/bin/agy"
        if failure:
            raise failure
        return {"sessionId": "session-1"}

    monkeypatch.setattr(agy_acp, "describe_agy_session", describe)
    status = settings._authentication_status("/bin/agy", "agy")
    assert status == problem if problem is None else status.startswith(problem)
    assert "example.test" not in (status or "") and "private" not in (status or "")

    async def inside_a_running_loop():
        return settings._authentication_status("/bin/agy", "agy")

    assert asyncio.run(inside_a_running_loop()) == status


def test_workspace_uses_agents_conventions_and_agy_tool_names(tmp_path):
    write_session_workspace(tmp_path, objective_config=Config(harness="agy"))
    assert (tmp_path / "AGENTS.md").is_file() and not (tmp_path / "CLAUDE.md").exists()
    assert (tmp_path / ".agents/skills/discover/SKILL.md").is_file()
    assert not (tmp_path / ".claude").exists()
    protocol = (tmp_path / "autofa_protocol.md").read_text()
    assert "You run on Antigravity CLI" in protocol
    # agy names an MCP tool mcp_<server>_<tool>, with single underscores.
    assert "(mcp_autofa_<tool>)" in protocol and "mcp__autofa__<tool>" not in protocol
    assert ".agents/skills/discover/implementation_recipes.md" in protocol
