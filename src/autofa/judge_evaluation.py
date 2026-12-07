# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Taxonomy-neutral HTTP judge evaluation with verified visual artifacts."""

from __future__ import annotations

import copy
import warnings
from collections import Counter
from typing import Any

from autofa.taxonomy.assets import (
    ASSET_INVESTIGATION_PROTOCOL,
    MAX_ASSET_ROUNDS,
    AssetEvidenceError,
    artifact_descriptors,
    asset_request_question,
    investigate_requests,
    task_input_indexes,
)
from autofa.taxonomy.models import ProviderResponse
from autofa.taxonomy.providers import (
    DecisionProvider,
    ProviderError,
    image_input_is_unsupported,
)

__all__ = ["evaluate_with_artifacts"]


def evaluate_with_artifacts(
    provider: DecisionProvider,
    *,
    state: dict[str, Any],
    questions: dict[str, dict[str, Any]],
    artifact_source: dict[str, Any] | None,
) -> tuple[ProviderResponse, tuple[dict[str, Any], ...], int]:
    """Evaluate structured questions, letting image-capable judges request artifacts."""
    visual_catalog = [
        item for item in artifact_descriptors(artifact_source) if item.get("renderable")
    ]
    if not visual_catalog or artifact_source is None:
        return provider.evaluate(state=state, questions=questions), (), 1
    state["available_assets"] = visual_catalog
    if not getattr(provider, "supports_images", False):
        return _evaluate_without_images(provider, state, questions, visual_catalog)

    multimodal_questions = {
        **questions,
        "asset_request": asset_request_question("assess the detector rubric"),
    }
    requested: set[tuple[int, int]] = set()
    usage: Counter[str] = Counter()
    state["asset_investigation_policy"] = (
        "Images attached to the task prompt are supplied up front. Request other visual "
        "artifacts only when needed. Missing or unavailable visual evidence requires "
        "insufficient evidence, not a text-only guess."
    )
    try:
        images, initial = investigate_requests(
            artifact_source,
            visual_catalog,
            [
                {"artifact_idx": index, "page": 1, "reason": "Attached to the task prompt."}
                for index in task_input_indexes(artifact_source, visual_catalog)
            ],
            requested=requested,
            trigger="task_input",
        )
    except AssetEvidenceError as exc:
        raise ProviderError(f"task input images are unusable: {exc}") from exc
    receipts: list[dict[str, Any]] = list(initial)
    base_state = state
    for round_index in range(MAX_ASSET_ROUNDS):
        call_state = {
            **base_state,
            "asset_investigation": {
                "round": round_index,
                "receipts": copy.deepcopy(receipts),
            },
        }
        try:
            response = provider.evaluate(
                state=call_state,
                questions=multimodal_questions,
                images=images or None,
            )
        except ProviderError as exc:
            if not images or not image_input_is_unsupported(exc):
                raise
            response, fallback_receipts, fallback_calls = _evaluate_without_images(
                provider, base_state, questions, visual_catalog
            )
            return (
                ProviderResponse(
                    model=response.model,
                    answers=response.answers,
                    usage=dict(usage + Counter(response.usage)),
                ),
                fallback_receipts,
                round_index + 1 + fallback_calls,
            )
        usage.update(response.usage)
        requests = _structured(response.answers, "asset_request").get("requests")
        if not requests:
            return (
                ProviderResponse(
                    model=response.model,
                    answers=response.answers,
                    usage=dict(usage),
                ),
                tuple(receipts),
                round_index + 1,
            )
        if round_index + 1 == MAX_ASSET_ROUNDS:
            raise ProviderError(
                f"judge continued requesting assets after {MAX_ASSET_ROUNDS} rounds"
            )
        try:
            new_images, new_receipts = investigate_requests(
                artifact_source,
                visual_catalog,
                requests,
                requested=requested,
                existing_images=images,
            )
        except AssetEvidenceError as exc:
            raise ProviderError(f"invalid judge asset request: {exc}") from exc
        if not new_receipts:
            raise ProviderError("judge requested only assets already investigated")
        images.extend(new_images)
        receipts.extend(new_receipts)
    raise AssertionError("asset investigation loop exhausted unexpectedly")


def _evaluate_without_images(
    provider: DecisionProvider,
    state: dict[str, Any],
    questions: dict[str, dict[str, Any]],
    visual_catalog: list[dict[str, Any]],
) -> tuple[ProviderResponse, tuple[dict[str, Any], ...], int]:
    warnings.warn(
        f"judge {getattr(provider, 'model', 'unknown')} does not accept images; "
        "continuing with text evidence only",
        UserWarning,
        stacklevel=2,
    )
    state["asset_investigation_policy"] = (
        "These visual artifacts exist but were not shown to this judge. Do not infer "
        "their contents. When the detector depends on them, report insufficient evidence."
    )
    receipts = tuple(
        {
            "protocol": ASSET_INVESTIGATION_PROTOCOL,
            "artifact": copy.deepcopy(item),
            "trigger": "judge_without_image_input",
            "status": "not_shown",
        }
        for item in visual_catalog
    )
    return provider.evaluate(state=state, questions=questions), receipts, 1


def _structured(answers: dict[str, dict[str, Any]], question_id: str) -> dict[str, Any]:
    answer = answers.get(question_id)
    if not isinstance(answer, dict) or answer.get("type") != "structured":
        raise ProviderError(f"judge answer {question_id!r} is not structured")
    value = answer.get("value")
    if not isinstance(value, dict):
        raise ProviderError(f"judge answer {question_id!r} has no structured value")
    return value
