# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared outcome rules for AutoFA workflows."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

Outcome = Literal["pass", "fail", "unscored"]
EvaluationOutcome = Literal["succeeded", "failed", "partial", "unknown"]


def evaluation_outcome(row: Mapping[str, Any]) -> EvaluationOutcome:
    """Return the evaluator-supplied task outcome without inventing a reward threshold."""
    explicit = row.get("evaluation_outcome")
    if isinstance(explicit, str):
        normalized = explicit.strip().lower().replace("-", "_").replace(" ", "_")
        aliases: dict[str, EvaluationOutcome] = {
            "success": "succeeded",
            "succeeded": "succeeded",
            "pass": "succeeded",
            "passed": "succeeded",
            "failure": "failed",
            "failed": "failed",
            "fail": "failed",
            "partial": "partial",
            "partially_succeeded": "partial",
            "unknown": "unknown",
            "unscored": "unknown",
        }
        if normalized in aliases:
            return aliases[normalized]
    is_correct = row.get("is_correct")
    if is_correct is True:
        return "succeeded"
    if is_correct is False:
        return "failed"
    return "unknown"


def is_failure_reward(reward: Any) -> bool:
    """Return whether a recorded reward is a numeric failure."""
    return (
        not isinstance(reward, bool)
        and isinstance(reward, (int, float))
        and not (isinstance(reward, float) and math.isnan(reward))
        and reward <= 0
    )


def is_healthy_scored(row: Mapping[str, Any]) -> bool:
    """Return whether a rollout has a usable numeric score."""
    reward = row.get("reward")
    return (
        row.get("status") == "ok"
        and row.get("ingest_status") == "ok"
        and row.get("error") is None
        and row.get("is_scored") is True
        and not isinstance(reward, bool)
        and isinstance(reward, (int, float))
        and not (isinstance(reward, float) and math.isnan(reward))
    )


def is_scored_failure(row: Mapping[str, Any]) -> bool:
    """Return the failure rule used by cohort selection and taxonomy."""
    reward = row.get("reward")
    return is_healthy_scored(row) and is_failure_reward(reward)


_STRING_LABELS = {"true": True, "false": False, "1": True, "0": False}


def string_outcome_label(value: str) -> bool | None:
    """Map a text outcome label to a bool, or None if unrecognised.

    This is the one shared string mapping: ``true``/``false``/``1``/``0``,
    matched case-insensitively. Callers decide what an unrecognised string
    means; the Gym reader and the Parquet readers both raise ``ValueError``.
    """
    return _STRING_LABELS.get(value.lower())


def parse_outcome_label(value: Any, *, field: str = "is_correct") -> bool:
    """Return a stored outcome label as a bool, mirroring the Gym reader.

    Text labels are matched case-insensitively against ``true``/``false``/
    ``1``/``0``; any other string raises ``ValueError``, as in
    ``gym_adapter._outcome``, because ``bool("false")`` is ``True`` and would
    silently read every failed outcome as a success. Binary labels are
    decoded as UTF-8 text first, for the same reason. Non-string values keep
    the plain ``bool`` conversion.
    """
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{field} must be a boolean") from None
    if isinstance(value, str):
        parsed = string_outcome_label(value)
        if parsed is None:
            raise ValueError(f"{field} must be a boolean")
        return parsed
    return bool(value)


def accuracy_is_correct(accuracy: Any) -> bool:
    """Return the accuracy fallback rule: a numeric score at the 0.5 threshold.

    A non-numeric string is read as an outcome label instead of falling
    through to ``bool()``, which would call ``"false"`` correct.
    """
    try:
        return float(accuracy) >= 0.5
    except (TypeError, ValueError):
        return parse_outcome_label(accuracy, field="accuracy")


_LABEL_ALIASES = ("resolved", "tb_is_resolved", "is_resolved", "correct")


def is_blank_outcome_label(value: Any) -> bool:
    return isinstance(value, (str, bytes)) and not value.strip()


def stored_is_correct(row: Mapping[str, Any]) -> bool | None:
    """Return the stored outcome label, or None when the row has none.

    A blank ``is_correct`` still falls back to the alias columns
    (``resolved`` and friends), as on main. With no alias value either, a
    blank label reads as ``False``, also as on main, rather than falling
    through to accuracy. A non-blank unrecognised label raises.
    """
    for field in ("is_correct", *_LABEL_ALIASES):
        value = row.get(field)
        if value is None or is_blank_outcome_label(value):
            continue
        return parse_outcome_label(value, field=field)
    if is_blank_outcome_label(row.get("is_correct")):
        return False
    return None


def discovery_is_correct(row: Mapping[str, Any]) -> bool:
    """Return the correctness rule used by discovery."""
    stored = stored_is_correct(row)
    if stored is not None:
        return stored
    accuracy = row.get("accuracy")
    if accuracy is not None:
        if is_blank_outcome_label(accuracy):
            return False
        return accuracy_is_correct(accuracy)
    reward = row.get("reward")
    return (
        not isinstance(reward, bool)
        and isinstance(reward, (int, float))
        and not (isinstance(reward, float) and math.isnan(reward))
        and reward >= 0.5
    )


def is_discovery_success(row: Mapping[str, Any]) -> bool:
    """Return whether a canonical rollout is a usable discovery negative."""
    return is_healthy_scored(row) and discovery_is_correct(row)


def efficiency_outcome(reward: Any) -> Outcome:
    """Return the reward grouping used by efficiency reports."""
    if reward is None or isinstance(reward, bool):
        return "unscored"
    try:
        value = float(reward)
    except (TypeError, ValueError):
        return "unscored"
    if math.isnan(value):
        return "unscored"
    return "pass" if value >= 1 else "fail"


def population_outcome(reward: Any) -> Outcome:
    """Group source-population rewards using a zero threshold."""
    if reward is None or isinstance(reward, bool):
        return "unscored"
    try:
        value = float(reward)
    except (TypeError, ValueError):
        return "unscored"
    if math.isnan(value):
        return "unscored"
    return "pass" if value > 0 else "fail"
