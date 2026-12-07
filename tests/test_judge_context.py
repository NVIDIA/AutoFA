# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from autofa.taxonomy import judge_context
from autofa.taxonomy.providers import OpenAIProvider
from autofa.taxonomy.trace_digest import DEFAULT_JUDGEMENT_CHARACTER_BUDGET


class _Model:
    def __init__(self, **fields: Any) -> None:
        self.fields = fields

    def model_dump(self) -> dict[str, Any]:
        return dict(self.fields)


class _NoAuthProvider(OpenAIProvider):
    def ensure_api_key(self) -> None:
        pass


def _endpoint(monkeypatch: pytest.MonkeyPatch, models: list[_Model] | Exception) -> list[str]:
    calls: list[str] = []

    def models_list() -> list[_Model]:
        calls.append("list")
        if isinstance(models, Exception):
            raise models
        return models

    client = SimpleNamespace(models=SimpleNamespace(list=models_list))
    client.with_options = lambda **kwargs: client
    monkeypatch.setattr("autofa.llm.hub.make_hub_client", lambda **kwargs: client)
    return calls


def _provider() -> OpenAIProvider:
    return _NoAuthProvider(
        endpoint="https://judge.example/v1",
        model="provider/example-judge",
        defer_api_key=True,
    )


def test_window_size_leaves_room_for_instructions_and_tokenizer_variance() -> None:
    assert judge_context.window_characters_for(1_050_000) == 1_491_000
    assert judge_context.window_characters_for(272_000) == 300_000
    with pytest.raises(ValueError, match="leaves no room for trace evidence"):
        judge_context.window_characters_for(16_000)


def test_endpoint_input_limit_sizes_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    _endpoint(monkeypatch, [
        _Model(id="other", max_input_tokens=8_000),
        _Model(id="provider/example-judge", max_input_tokens=1_050_000, max_output_tokens=128_000),
    ])

    budget = judge_context.resolve_window_budget(None, _provider())

    assert budget.characters == 1_491_000
    assert budget.max_input_tokens == 1_050_000
    assert "1,050,000 from judge endpoint" in budget.describe()


def test_explicit_window_size_skips_the_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _endpoint(monkeypatch, [
        _Model(id="provider/example-judge", max_input_tokens=1_000_000)
    ])

    budget = judge_context.resolve_window_budget(700_000, _provider())

    assert (budget.characters, budget.source) == (700_000, "--window-max-chars")
    assert calls == []


@pytest.mark.parametrize("models", [
    [_Model(id="provider/example-judge")],
    [_Model(id="another-model", max_input_tokens=1_000_000)],
    RuntimeError("models endpoint unavailable"),
])
def test_unadvertised_input_limit_keeps_the_default_window(
    monkeypatch: pytest.MonkeyPatch, models: Any,
) -> None:
    _endpoint(monkeypatch, models)

    budget = judge_context.resolve_window_budget(None, _provider())

    assert budget.characters == DEFAULT_JUDGEMENT_CHARACTER_BUDGET
    assert budget.max_input_tokens is None
    assert "not advertised" in budget.describe()


def test_agentic_detection_keeps_the_default_window() -> None:
    budget = judge_context.resolve_window_budget(None, None)

    assert budget.characters == DEFAULT_JUDGEMENT_CHARACTER_BUDGET


def test_input_limit_is_read_from_common_metadata_shapes() -> None:
    assert judge_context.model_input_limit({"context_length": 200_000}) == 200_000
    assert judge_context.model_input_limit({"model_info": {"max_input_tokens": 400_000}}) == 400_000
    assert judge_context.model_input_limit({"max_model_len": 131_072}) == 131_072
    assert judge_context.model_input_limit({"max_input_tokens": "1000000"}) is None
    assert judge_context.model_input_limit(
        {
            "context_length": 1_050_000,
            "model_info": {"max_input_tokens": 131_072},
        }
    ) == 131_072
