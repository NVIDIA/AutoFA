# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Outcome-scoped evidence projections for detector judges.

The projection is structural: model-visible trace text and tool payloads stay opaque, while
known outcome, evaluator, and provenance containers are excluded. This preserves what the
candidate saw and did without exposing the benchmark's external judgement.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from autofa.data.artifact_evidence import is_reference_artifact
from autofa.data.execution_policy import is_evaluation_record
from autofa.taxonomy.trace_digest import serialized_characters
from autofa.taxonomy.trace_windows import build_trace_judgement_windows

EvidenceScope = Literal["trace_only", "with_outcome"]

_EVALUATION_ACTORS = frozenset(
    {"evaluation", "evaluator", "grader", "judge", "reward", "scorer", "verifier"}
)
_DENIED_KEYS = frozenset(
    {
        "coverage",
        "coverage_metadata",
        "correct",
        "correctness",
        "error_extract",
        "evidence_quality",
        "evidence_receipt",
        "fail",
        "failed",
        "failure",
        "failure_index",
        "grade",
        "grader",
        "grader_result",
        "grading",
        "metric",
        "metrics",
        "observed_event",
        "observed_outcome",
        "outcome",
        "outcome_cause",
        "outcome_evidence",
        "pass",
        "passed",
        "raw_outcome",
        "reward",
        "rewards",
        "score",
        "scores",
        "source_provenance",
        "status",
        "success",
        "successful",
        "verdict",
        "verifier",
        "verifier_artifacts",
    }
)
_TRACE_CONTAINER_FIELDS = frozenset(
    {
        "ordered_trace",
        "task_anchor",
        "terminal_anchor",
    }
)
_EVENT_FIELDS = frozenset(
    {
        "event_ref",
        "event_idx",
        "lane",
        "role",
        "kind",
        "phase",
        "parts",
        "text",
        "full_reason",
        "tool_calls",
        "source_event_id",
        "step_id",
        "source",
        "reasoning",
        "message",
        "observation",
        "observation_data",
        "paired_step_index",
        "result_step_indices",
    }
)
_EVENT_REF_FIELDS = frozenset({"lane", "event_idx", "kind", "role", "phase"})
_TOOL_CALL_FIELDS = frozenset(
    {
        "event_idx",
        "call_idx",
        "tool_name",
        "args",
        "args_full",
        "arguments",
        "result",
        "result_event_idx",
        "scope",
        "same_failure_as_event_idx",
    }
)
_PART_FIELDS = frozenset(
    {
        "part_idx",
        "type",
        "kind",
        "role",
        "text",
        "content",
        "mime",
        "mime_type",
        "name",
        "arguments",
        "input_text",
        "output_text",
    }
)
_ROLLOUT_FIELDS = frozenset(
    {"run_id", "task_id", "repeat", "agent_ref", "n_events", "n_tool_calls"}
)
_SOURCE_FIELDS = frozenset(
    {
        "kind",
        "base_url",
        "store_id",
        "run_id",
        "trace_export_sha256",
        "export_generation",
    }
)
_ARTIFACT_FIELDS = frozenset(
    {
        "artifact_idx",
        "name",
        "kind",
        "role",
        "origin",
        "mime",
        "mime_type",
        "size_bytes",
        "sha256",
        "completeness",
        "lane",
        "event_idx",
        "part_idx",
        "call_idx",
        "agent_ref",
        "run_id",
        "task_id",
        "repeat",
        "source_kind",
        "text",
        "text_error",
    }
)
_CANDIDATE_OUTPUT_FIELDS = frozenset(
    {"id", "kind", "name", "content", "full_characters", "artifact_chunk"}
)
_RESOURCE_FIELDS = frozenset(
    {"tool_definitions", "prompt_messages", "prompt_summaries", "relations"}
)
_TRACE_SCOPE_FIELDS = frozenset({"identity", "event_lane"})


@dataclass(frozen=True)
class DetectorEvidenceView:
    """Independent evidence objects ready to pass to a detector judge."""

    incident: dict[str, Any]
    windows: list[dict[str, Any]]
    artifact_source: dict[str, Any] | None

    @property
    def sha256(self) -> str:
        """Return a content identity for exactly the evidence exposed to the judge."""
        encoded = json.dumps(
            {
                "incident": self.incident,
                "windows": self.windows,
                "artifact_source": self.artifact_source,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def project_detector_evidence(
    incident: dict[str, Any],
    windows: list[dict[str, Any]] | None = None,
    artifact_source: dict[str, Any] | None = None,
    *,
    scope: EvidenceScope,
    max_serialized_characters: int | None = None,
) -> DetectorEvidenceView:
    """Return one consistently scoped, deeply copied detector evidence view."""
    projected_incident = project_incident(incident, scope=scope)
    projected_windows = project_windows(windows or [], scope=scope)
    if (
        scope == "trace_only"
        and max_serialized_characters is not None
    ):
        projected_windows = _rebuild_windows(
            projected_incident,
            max_serialized_characters=max_serialized_characters,
        )
    return DetectorEvidenceView(
        incident=projected_incident,
        windows=projected_windows,
        artifact_source=project_artifact_source(artifact_source, scope=scope),
    )


def _rebuild_windows(
    incident: dict[str, Any],
    *,
    max_serialized_characters: int,
) -> list[dict[str, Any]]:
    evidence = incident.get("evidence")
    observation = next(
        (
            item.get("observation")
            for item in evidence
            if isinstance(item, dict) and isinstance(item.get("observation"), dict)
        ),
        None,
    ) if isinstance(evidence, list) else None
    if not isinstance(observation, dict):
        return []
    if serialized_characters(observation) <= max_serialized_characters:
        return []
    return project_windows(
        build_trace_judgement_windows(
            observation,
            max_serialized_characters=max_serialized_characters,
        ),
        scope="trace_only",
    )


def project_incident(
    incident: dict[str, Any],
    *,
    scope: EvidenceScope,
) -> dict[str, Any]:
    """Project a taxonomy incident for the selected detector evidence scope."""
    _check_scope(scope)
    if scope == "with_outcome":
        return deepcopy(incident)
    if not isinstance(incident, dict):
        raise TypeError("incident must be a dictionary")

    projected = {
        key: (
            deepcopy(value)
            if _key(key) in {"task", "task_input", "terminal_state"}
            else _safe_metadata(value)
        )
        for key, value in incident.items()
        if _key(key) in {"id", "task", "task_input", "terminal_state"}
    }
    evidence = incident.get("evidence")
    if isinstance(evidence, list):
        projected["evidence"] = [
            clean
            for item in evidence
            if isinstance(item, dict)
            for clean in [_project_evidence_item(item)]
            if clean
        ]
    return projected


def project_windows(
    windows: list[dict[str, Any]],
    *,
    scope: EvidenceScope,
) -> list[dict[str, Any]]:
    """Project judgement windows without mutating their shared anchors or events."""
    _check_scope(scope)
    if scope == "with_outcome":
        return deepcopy(windows)
    if not isinstance(windows, list):
        raise TypeError("windows must be a list")
    return [_project_window(window) for window in windows if isinstance(window, dict)]


def project_artifact_source(
    artifact_source: dict[str, Any] | None,
    *,
    scope: EvidenceScope,
) -> dict[str, Any] | None:
    """Retain only normalized trace and candidate outputs from an artifact source."""
    _check_scope(scope)
    if artifact_source is None:
        return None
    if scope == "with_outcome":
        return deepcopy(artifact_source)
    if not isinstance(artifact_source, dict):
        raise TypeError("artifact_source must be a dictionary or None")
    trace = artifact_source.get("trace")
    return {"trace": _project_artifact_trace(trace)} if isinstance(trace, dict) else {}


def _check_scope(scope: EvidenceScope) -> None:
    if scope not in {"trace_only", "with_outcome"}:
        raise ValueError(f"unsupported detector evidence scope: {scope!r}")


def _project_evidence_item(item: dict[str, Any]) -> dict[str, Any]:
    clean = {
        key: deepcopy(value)
        for key, value in item.items()
        if _key(key) in {"evidence_id", "id", "kind"}
    }
    observation = item.get("observation")
    if isinstance(observation, dict):
        clean["observation"] = _project_observation(observation)
    return clean


def _project_observation(observation: dict[str, Any]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    for field in _TRACE_CONTAINER_FIELDS:
        value = observation.get(field)
        if isinstance(value, list):
            projected[field] = _project_events(value)
    for field in ("task", "task_input", "terminal_state"):
        if field in observation:
            projected[field] = deepcopy(observation[field])
    lanes = observation.get("auxiliary_lanes")
    if isinstance(lanes, list):
        projected["auxiliary_lanes"] = _project_auxiliary_lanes(lanes)
    resources = observation.get("trace_resources")
    if isinstance(resources, dict):
        projected["trace_resources"] = _project_resources(resources)
    patches = _candidate_output_artifacts(
        observation.get("candidate_output_artifacts")
    )
    patches.extend(_candidate_items(observation.get("outcome_evidence")))
    if patches:
        projected["candidate_output_artifacts"] = _unique_candidate_outputs(patches)
    return projected


def _project_window(window: dict[str, Any]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    metadata = window.get("window")
    if isinstance(metadata, dict):
        projected["window"] = _safe_metadata(metadata)
    for field in _TRACE_CONTAINER_FIELDS:
        value = window.get(field)
        if isinstance(value, list):
            projected[field] = _project_events(value)
    lanes = window.get("auxiliary_lanes")
    if isinstance(lanes, list):
        projected["auxiliary_lanes"] = _project_auxiliary_lanes(lanes)
    resources = window.get("trace_resources")
    if isinstance(resources, dict):
        projected["trace_resources"] = _project_resources(resources)
    for field in ("task", "task_input", "terminal_state"):
        if field in window:
            projected[field] = deepcopy(window[field])
    patches = _candidate_output_artifacts(window.get("candidate_output_artifacts"))
    patches.extend(_candidate_items(window.get("outcome_evidence")))
    if patches:
        projected["candidate_output_artifacts"] = _unique_candidate_outputs(patches)
    return projected


def _project_auxiliary_lanes(lanes: list[Any]) -> list[dict[str, Any]]:
    projected = []
    for lane in lanes:
        if not isinstance(lane, dict) or _evaluation_record(lane):
            continue
        clean = {
            key: _safe_metadata(value)
            for key, value in lane.items()
            if _key(key) in {"lane", "ordering"}
        }
        events = lane.get("ordered_trace")
        if isinstance(events, list):
            clean["ordered_trace"] = _project_events(events)
        calls = lane.get("unattached_tool_calls")
        if isinstance(calls, list):
            clean["unattached_tool_calls"] = _project_tool_calls(calls)
        projected.append(clean)
    return projected


def _project_events(events: list[Any]) -> list[dict[str, Any]]:
    return [
        clean
        for event in events
        if isinstance(event, dict) and not _evaluation_record(event)
        for clean in [_project_event(event)]
    ]


def _project_event(event: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in event.items():
        name = _key(key)
        if name not in _EVENT_FIELDS or name in _DENIED_KEYS:
            continue
        if name == "event_ref" and isinstance(value, dict):
            clean[key] = {
                child_key: deepcopy(child)
                for child_key, child in value.items()
                if _key(child_key) in _EVENT_REF_FIELDS
            }
        elif name == "parts" and isinstance(value, list):
            clean[key] = [_project_part(part) for part in value if isinstance(part, dict)]
        elif name == "tool_calls" and isinstance(value, list):
            clean[key] = _project_tool_calls(value)
        elif name == "text":
            clean[key] = _project_trace_text(value)
        else:
            clean[key] = deepcopy(value)
    return clean


def _project_part(part: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(value)
        for key, value in part.items()
        if _key(key) in _PART_FIELDS and _key(key) not in _DENIED_KEYS
    }


def _project_tool_calls(calls: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            key: deepcopy(value)
            for key, value in call.items()
            if _key(key) in _TOOL_CALL_FIELDS and _key(key) not in _DENIED_KEYS
        }
        for call in calls
        if isinstance(call, dict) and not _evaluation_record(call)
    ]


def _project_trace_text(value: Any) -> Any:
    # Event text is evidence the candidate could see or produced. Keep it opaque instead of
    # interpreting mentions of rewards, graders, or hypothetical checks as external outcomes.
    return deepcopy(value)


def _candidate_items(value: Any) -> list[dict[str, Any]]:
    items = value.get("items") if isinstance(value, dict) else None
    if not isinstance(items, list):
        return []
    projected = []
    for item in items:
        if not isinstance(item, dict) or _evaluation_record(item):
            continue
        name = str(item.get("id") or "")
        kind = str(item.get("kind") or "")
        path = str(item.get("source_path") or "")
        if not (
            kind == "candidate_patch"
            or name == "candidate-patch"
            or path == "model_patch"
            or path.endswith("/model.patch")
        ):
            continue
        clean: dict[str, Any] = {
            "id": name or "candidate-patch",
            "kind": "candidate_patch",
            "name": "model.patch",
        }
        if "text" in item:
            clean["content"] = deepcopy(item["text"])
        metadata = item.get("value")
        if isinstance(metadata, dict) and type(metadata.get("full_characters")) is int:
            clean["full_characters"] = metadata["full_characters"]
        projected.append(clean)
    return projected


def _candidate_output_artifacts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        {
            key: deepcopy(item)
            for key, item in artifact.items()
            if _key(key) in _CANDIDATE_OUTPUT_FIELDS
        }
        for artifact in value
        if isinstance(artifact, dict)
    ]


def _unique_candidate_outputs(
    artifacts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for artifact in artifacts:
        identity = json.dumps(
            artifact, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        if identity not in seen:
            seen.add(identity)
            unique.append(artifact)
    return unique


def _project_resources(resources: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (
            _visible_value(value)
            if _key(key) == "tool_definitions"
            else _safe_metadata(value)
        )
        for key, value in resources.items()
        if _key(key) in _RESOURCE_FIELDS
    }


def _project_artifact_trace(trace: dict[str, Any]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    scope = trace.get("evidence_scope")
    if isinstance(scope, dict):
        projected["evidence_scope"] = {
            key: _safe_metadata(value)
            for key, value in scope.items()
            if _key(key) in _TRACE_SCOPE_FIELDS
        }
    steps = trace.get("steps")
    if isinstance(steps, list):
        projected["steps"] = _project_events(steps)
    execution = trace.get("execution")
    if isinstance(execution, dict):
        projected["execution"] = _project_execution(execution)
    return projected


def _project_execution(execution: dict[str, Any]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    rollout = execution.get("rollout")
    if isinstance(rollout, dict):
        projected["rollout"] = {
            key: deepcopy(value)
            for key, value in rollout.items()
            if _key(key) in _ROLLOUT_FIELDS
        }
    source = execution.get("source")
    if isinstance(source, dict):
        projected["source"] = {
            key: deepcopy(value)
            for key, value in source.items()
            if _key(key) in _SOURCE_FIELDS
        }
    events = execution.get("events")
    if isinstance(events, list):
        projected["events"] = _project_events(events)
    calls = execution.get("tool_calls")
    if isinstance(calls, list):
        projected["tool_calls"] = _project_tool_calls(calls)
    artifacts = execution.get("artifacts")
    if isinstance(artifacts, list):
        projected["artifacts"] = [
            _project_candidate_artifact(artifact)
            for artifact in artifacts
            if isinstance(artifact, dict) and _is_candidate_artifact(artifact)
        ]
    for field in _RESOURCE_FIELDS:
        values = execution.get(field)
        if isinstance(values, list):
            projected[field] = [
                _safe_metadata(value)
                for value in values
                if not _evaluation_record(value)
            ]
    availability = execution.get("availability")
    if isinstance(availability, dict):
        projected["availability"] = {
            field: _project_availability(availability.get(field))
            for field in ("events", "tool_calls", "artifacts")
            if field in projected and isinstance(availability.get(field), dict)
        }
    return projected


def _is_candidate_artifact(artifact: dict[str, Any]) -> bool:
    return (
        artifact.get("role") in {"input", "output"}
        and not is_reference_artifact(artifact)
        and not _evaluation_record(artifact)
    )


def _project_availability(value: Any) -> dict[str, Any]:
    """Keep source completeness without exposing evaluation payloads."""
    if not isinstance(value, dict):
        return {}
    return {
        key: deepcopy(child)
        for key, child in value.items()
        if _key(key) in {"status", "reason", "error", "completeness"}
    }


def _project_candidate_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(value)
        for key, value in artifact.items()
        if _key(key) in _ARTIFACT_FIELDS
    }


def _visible_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_visible_value(item) for item in value if not _evaluation_record(item)]
    if not isinstance(value, dict):
        return deepcopy(value)
    return {
        key: _visible_value(child)
        for key, child in value.items()
        if not _evaluation_record(child)
    }


def _safe_metadata(value: Any) -> Any:
    if isinstance(value, list):
        return [_safe_metadata(item) for item in value if not _evaluation_record(item)]
    if not isinstance(value, dict):
        return deepcopy(value)
    return {
        key: _safe_metadata(child)
        for key, child in value.items()
        if _key(key) not in _DENIED_KEYS and not _evaluation_record(child)
    }


def _evaluation_record(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    references = [value]
    event_ref = value.get("event_ref")
    if isinstance(event_ref, dict):
        references.append(event_ref)
    return is_evaluation_record(value) or any(
        token in _EVALUATION_ACTORS
        for reference in references
        for field in ("role", "lane", "actor", "source", "origin")
        for token in _tokens(reference.get(field))
    )


def _tokens(value: Any) -> tuple[str, ...]:
    if not isinstance(value, str):
        return ()
    return tuple(token for token in re.split(r"[\s/.:_-]+", value.lower()) if token)


def _key(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_")


__all__ = [
    "DetectorEvidenceView",
    "EvidenceScope",
    "project_artifact_source",
    "project_detector_evidence",
    "project_incident",
    "project_windows",
]
