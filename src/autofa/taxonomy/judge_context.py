# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size trace judgement windows from the judge's advertised input limit."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .trace_digest import DEFAULT_JUDGEMENT_CHARACTER_BUDGET

log = logging.getLogger(__name__)

# Measured on agent traces: 512,000 window characters plus judge instructions reached
# 278,000 input tokens, about 1.9 characters per token. Stay below that ratio.
CHARACTERS_PER_TOKEN = 1.8
# Instructions, rubric, citation guide, schema and the first-pass receipt sit outside
# the window budget, and token counts vary between tokenizers.
RESERVED_INPUT_TOKENS = 64_000
RESERVED_INPUT_FRACTION = 0.15
MODEL_METADATA_TIMEOUT_SECONDS = 30.0
_INPUT_LIMIT_FIELDS = ("max_input_tokens", "context_length", "context_window", "max_model_len")


@dataclass(frozen=True)
class WindowBudget:
    characters: int
    source: str
    max_input_tokens: int | None = None

    def describe(self) -> str:
        if self.max_input_tokens is not None:
            return (
                f"window budget {self.characters:,} chars "
                f"(judge max_input_tokens {self.max_input_tokens:,} from {self.source})"
            )
        return f"window budget {self.characters:,} chars ({self.source})"


def window_characters_for(max_input_tokens: int) -> int:
    reserve = RESERVED_INPUT_TOKENS + int(max_input_tokens * RESERVED_INPUT_FRACTION)
    usable = max(0, max_input_tokens - reserve)
    characters = int(usable * CHARACTERS_PER_TOKEN) // 1_000 * 1_000
    if characters < 1:
        raise ValueError(
            f"judge max_input_tokens {max_input_tokens:,} leaves no room for trace evidence"
        )
    return characters


def model_input_limit(entry: Mapping[str, Any]) -> int | None:
    sections = [entry, entry.get("model_info"), entry.get("top_provider")]
    for field in _INPUT_LIMIT_FIELDS:
        for section in sections:
            if not isinstance(section, Mapping):
                continue
            value = section.get(field)
            if type(value) is int and value > 0:
                return value
    return None


def judge_max_input_tokens(provider: Any) -> int | None:
    """Return the judge model's input limit from its endpoint, or None if not advertised."""
    from autofa.llm.hub import make_hub_client

    try:
        provider.ensure_api_key()
        client = make_hub_client(
            api_key=provider.api_key,
            base_url=str(provider.endpoint),
            api_key_env=provider.api_key_env,
        )
        if hasattr(client, "with_options"):
            client = client.with_options(timeout=MODEL_METADATA_TIMEOUT_SECONDS, max_retries=1)
        for model in client.models.list():
            entry = model.model_dump() if hasattr(model, "model_dump") else dict(model)
            if entry.get("id") == provider.model:
                return model_input_limit(entry)
    except Exception as exc:  # noqa: BLE001 - metadata is optional; fall back to the default
        log.info("judge model metadata unavailable: %s", exc)
    return None


def resolve_window_budget(requested: int | None, provider: Any | None) -> WindowBudget:
    """Use an explicit budget, else size windows from the judge's input limit."""
    if requested is not None:
        return WindowBudget(requested, "--window-max-chars")
    limit = judge_max_input_tokens(provider) if provider is not None else None
    if limit is None:
        return WindowBudget(
            DEFAULT_JUDGEMENT_CHARACTER_BUDGET, "default; judge input limit not advertised"
        )
    return WindowBudget(window_characters_for(limit), "judge endpoint", max_input_tokens=limit)
