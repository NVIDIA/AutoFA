# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detector evidence-scope projections exclude external outcomes before judging."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from autofa import trace
from autofa.detectors.evidence import (
    DetectorEvidenceView,
    EvidenceScope,
    project_artifact_source,
    project_detector_evidence,
    project_incident,
    project_windows,
)
from autofa.taxonomy.classifier import available_references
from autofa.taxonomy.trace_digest import serialized_characters

TASK = "TASK_CANARY_THAT_MUST_SURVIVE"
FINAL = "FINAL_STATE_CANARY_THAT_MUST_SURVIVE"
PATCH = "diff --git a/app.py b/app.py\n+PATCH_CANARY_THAT_MUST_SURVIVE\n"
SECRETS = {
    "reward": "SECRET_REWARD_CANARY",
    "outcome": "SECRET_OUTCOME_EVIDENCE_CANARY",
    "verifier": "SECRET_VERIFIER_CANARY",
    "coverage": "SECRET_COVERAGE_CANARY",
    "provenance": "SECRET_SOURCE_PROVENANCE_CANARY",
    "raw": "SECRET_RAW_OUTCOME_CANARY",
    "artifact_name": "SECRET_VERIFIER_ARTIFACT_NAME_CANARY",
    "artifact_content": "SECRET_VERIFIER_ARTIFACT_CONTENT_CANARY",
    "window": "SECRET_WINDOW_OUTCOME_CANARY",
    "source": "SECRET_ARTIFACT_SOURCE_CANARY",
    "grader": "SECRET_GRADER_EVENT_CANARY",
    "pass": "SECRET_PASS_CANARY",
    "fail": "SECRET_FAIL_CANARY",
    "metric": "SECRET_METRIC_CANARY",
}


def _event(index: int, role: str, text: str, **extra: Any) -> dict[str, Any]:
    return {
        "event_ref": {"event_idx": index, "lane": "", "role": role, "kind": "message"},
        "text": {"full": text, "characters": len(text)},
        "tool_calls": [],
        **extra,
    }


def _raw_event(index: int, role: str, text: str, **extra: Any) -> dict[str, Any]:
    return {
        "event_idx": index,
        "lane": "",
        "role": role,
        "parts": [{"part_idx": 0, "text": text}],
        **extra,
    }


def _outcome_evidence(secret: str) -> dict[str, Any]:
    return {
        "semantics": "judge",
        "observed_outcome": {
            "reward": SECRETS["reward"],
            "passed": SECRETS["pass"],
            "failed": SECRETS["fail"],
        },
        "items": [
            {
                "id": "candidate-patch",
                "kind": "candidate_patch",
                "subject": "candidate",
                "source_path": "rollout.artifacts/model.patch",
                "text": PATCH,
                "value": {"full_characters": len(PATCH)},
            },
            {
                "id": "judge-result",
                "kind": "evaluator_result",
                "value": secret,
                "metrics": {"accuracy": SECRETS["metric"]},
            },
        ],
    }


def _incident() -> dict[str, Any]:
    return {
        "id": "run:task:0",
        "task": TASK,
        "observed_event": f"reward={SECRETS['reward']}",
        "source_provenance": {"marker": SECRETS["provenance"]},
        "reward": SECRETS["reward"],
        "pass": SECRETS["pass"],
        "failed": SECRETS["fail"],
        "evidence": [
            {
                "evidence_id": "ordered-trace",
                "kind": "bounded_ordered_trace_digest",
                "observation": {
                    "ordered_trace": [
                        _event(0, "user", TASK, reward=SECRETS["reward"]),
                        _event(1, "assistant", FINAL),
                        _event(2, "grader", SECRETS["grader"]),
                    ],
                    "outcome_evidence": _outcome_evidence(SECRETS["outcome"]),
                    "verifier_artifacts": [
                        {
                            "name": SECRETS["artifact_name"],
                            "text": SECRETS["artifact_content"],
                        }
                    ],
                    "coverage": {"marker": SECRETS["coverage"]},
                    "metrics": {"marker": SECRETS["metric"]},
                    "evidence_receipt": {
                        "raw_outcome": {"marker": SECRETS["raw"]},
                    },
                },
            }
        ],
    }


def _windows() -> list[dict[str, Any]]:
    return [
        {
            "window": {
                "index": 0,
                "count": 1,
                "scope": "primary_lane",
                "status": SECRETS["pass"],
            },
            "task_anchor": [_event(0, "user", TASK)],
            "terminal_anchor": [_event(1, "assistant", FINAL)],
            "ordered_trace": [_event(1, "assistant", FINAL)],
            "outcome_evidence": _outcome_evidence(SECRETS["window"]),
            "verifier_artifacts": [{"text": SECRETS["verifier"]}],
            "coverage": {"marker": SECRETS["coverage"]},
            "failure_index": [{"marker": SECRETS["fail"]}],
            "raw_outcome": {"marker": SECRETS["raw"]},
        }
    ]


def _artifact_source() -> dict[str, Any]:
    return {
        "trace": {
            "steps": [
                {
                    "step_id": 0,
                    "source": "user",
                    "message": TASK,
                    "metadata": {"reward": SECRETS["reward"]},
                },
                {"step_id": 1, "source": "assistant", "message": FINAL},
                {"step_id": 2, "source": "grader", "message": SECRETS["grader"]},
            ],
            "evidence_scope": {
                "identity": "evalrdl_tables_v1",
                "source_provenance": SECRETS["source"],
            },
            "execution": {
                "rollout": {
                    "run_id": "run",
                    "task_id": "task",
                    "repeat": 0,
                    "n_events": 3,
                    "reward": SECRETS["reward"],
                    "outcome": SECRETS["outcome"],
                },
                "source": {
                    "kind": "trace_api",
                    "base_url": "https://data.example",
                    "source_provenance": SECRETS["source"],
                },
                "events": [
                    _raw_event(0, "user", TASK, metrics={"marker": SECRETS["metric"]}),
                    _raw_event(1, "assistant", FINAL),
                    _raw_event(2, "evaluator", SECRETS["grader"]),
                ],
                "tool_calls": [],
                "artifacts": [
                    {
                        "artifact_idx": 1,
                        "name": "model.patch",
                        "kind": "patch",
                        "role": "output",
                        "text": PATCH,
                    },
                    {
                        "artifact_idx": 2,
                        "name": SECRETS["artifact_name"],
                        "kind": "log",
                        "role": "verifier",
                        "text": SECRETS["artifact_content"],
                    },
                ],
                "provenance": [{"marker": SECRETS["provenance"]}],
                "raw_outcome": {"marker": SECRETS["raw"]},
                "availability": {
                    "events": {"status": "available"},
                    "tool_calls": {"status": "available"},
                    "artifacts": {"status": "available"},
                },
            },
        },
        "outcome_evidence": SECRETS["outcome"],
    }


def _assert_no_secret(value: Any) -> None:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
    for marker in SECRETS.values():
        assert marker not in serialized


def test_trace_only_removes_outcomes_and_keeps_task_trace_terminal_and_patch() -> None:
    incident = _incident()
    windows = _windows()
    artifact_source = _artifact_source()
    originals = copy.deepcopy((incident, windows, artifact_source))

    view = project_detector_evidence(
        incident,
        windows,
        artifact_source,
        scope="trace_only",
    )

    assert isinstance(view, DetectorEvidenceView)
    _assert_no_secret((view.incident, view.windows, view.artifact_source))
    visible = json.dumps(view.incident, ensure_ascii=False)
    assert TASK in visible
    assert FINAL in visible
    observation = view.incident["evidence"][0]["observation"]
    assert observation["candidate_output_artifacts"][0]["content"] == PATCH
    assert available_references(view.incident)[3] == {"candidate-patch"}
    window_text = json.dumps(view.windows, ensure_ascii=False)
    assert TASK in window_text
    assert FINAL in window_text
    assert view.windows[0]["candidate_output_artifacts"][0]["content"] == PATCH
    source_text = json.dumps(view.artifact_source, ensure_ascii=False)
    assert TASK in source_text
    assert FINAL in source_text
    assert trace.artifacts(view.artifact_source or {}) == [
        {
            "artifact_idx": 1,
            "name": "model.patch",
            "kind": "patch",
            "role": "output",
            "text": PATCH,
        }
    ]
    assert (incident, windows, artifact_source) == originals


def test_with_outcome_returns_independent_unchanged_copies() -> None:
    incident = _incident()
    windows = _windows()
    artifact_source = _artifact_source()

    view = project_detector_evidence(
        incident,
        windows,
        artifact_source,
        scope="with_outcome",
    )

    assert view.incident == incident and view.incident is not incident
    assert view.windows == windows and view.windows is not windows
    assert view.artifact_source == artifact_source and view.artifact_source is not artifact_source
    view.incident["id"] = "changed"
    view.windows[0]["window"]["index"] = 9
    assert artifact_source is not None and view.artifact_source is not None
    view.artifact_source["trace"]["execution"]["rollout"]["run_id"] = "changed"
    assert incident["id"] == "run:task:0"
    assert windows[0]["window"]["index"] == 0
    assert artifact_source["trace"]["execution"]["rollout"]["run_id"] == "run"


def test_trace_only_preserves_partial_resource_availability() -> None:
    source = _artifact_source()
    source["trace"]["execution"]["availability"]["tool_calls"] = {
        "status": "partial",
        "reason": "truncated",
    }

    projected = project_artifact_source(source, scope="trace_only")

    assert projected is not None
    assert projected["trace"]["execution"]["availability"]["tool_calls"] == {
        "status": "partial",
        "reason": "truncated",
    }


def test_trace_only_keeps_model_visible_input_artifacts() -> None:
    source = _artifact_source()
    source["trace"]["execution"]["artifacts"].append(
        {
            "artifact_idx": 3,
            "name": "task-diagram.png",
            "kind": "image",
            "role": "input",
            "mime_type": "image/png",
        }
    )

    projected = project_artifact_source(source, scope="trace_only")

    assert projected is not None
    assert [item["name"] for item in trace.artifacts(projected)] == [
        "model.patch",
        "task-diagram.png",
    ]


def test_trace_only_recomputes_windowing_after_outcome_projection() -> None:
    view = project_detector_evidence(
        _incident(),
        _windows(),
        _artifact_source(),
        scope="trace_only",
        max_serialized_characters=100_000,
    )

    assert view.windows == []
    assert view.incident["evidence"][0]["observation"]["candidate_output_artifacts"]


def test_trace_only_preserves_existing_candidate_output_artifacts() -> None:
    incident = _incident()
    observation = incident["evidence"][0]["observation"]
    observation.pop("outcome_evidence")
    observation["candidate_output_artifacts"] = [
        {
            "id": "candidate-patch",
            "kind": "candidate_patch",
            "name": "model.patch",
            "content": PATCH,
        }
    ]

    projected = project_incident(incident, scope="trace_only")

    assert projected["evidence"][0]["observation"]["candidate_output_artifacts"] == [
        {
            "id": "candidate-patch",
            "kind": "candidate_patch",
            "name": "model.patch",
            "content": PATCH,
        }
    ]


def test_trace_only_ignores_evaluator_items_named_like_candidate_patches() -> None:
    incident = _incident()
    incident["evidence"][0]["observation"]["outcome_evidence"] = {
        "items": [
            {
                "id": "grader-patch",
                "kind": "evaluator_result",
                "actor": "grader",
                "source_path": "grading/model.patch",
                "text": "reference solution",
            },
            {
                "id": "candidate-patch",
                "kind": "candidate_patch",
                "source_path": "rollout.artifacts/model.patch",
                "text": PATCH,
            },
        ]
    }

    projected = project_incident(incident, scope="trace_only")

    assert projected["evidence"][0]["observation"]["candidate_output_artifacts"] == [
        {
            "id": "candidate-patch",
            "kind": "candidate_patch",
            "name": "model.patch",
            "content": PATCH,
        }
    ]


def test_large_candidate_patch_is_chunked_into_bounded_dedicated_windows() -> None:
    incident = _incident()
    observation = incident["evidence"][0]["observation"]
    observation["candidate_output_artifacts"] = [
        {
            "id": "candidate-patch",
            "kind": "candidate_patch",
            "name": "model.patch",
            "content": "diff-line\n" * 4_000,
        }
    ]
    observation.pop("outcome_evidence")

    view = project_detector_evidence(
        incident,
        [],
        None,
        scope="trace_only",
        max_serialized_characters=2_000,
    )

    patch_windows = [
        window
        for window in view.windows
        if window["window"]["scope"] == "candidate_output_artifacts"
    ]
    assert patch_windows
    assert all(serialized_characters(window) <= 2_000 for window in view.windows)
    chunks = [
        artifact
        for window in patch_windows
        for artifact in window["candidate_output_artifacts"]
    ]
    assert all("artifact_chunk" in artifact for artifact in chunks)
    assert "".join(
        artifact["content"]
        for artifact in sorted(
            chunks, key=lambda artifact: artifact["artifact_chunk"]["index"]
        )
    ) == "diff-line\n" * 4_000


def test_public_projection_functions_validate_scope_and_copy() -> None:
    scope: EvidenceScope = "trace_only"
    assert project_incident(_incident(), scope=scope)["id"] == "run:task:0"
    assert project_windows(_windows(), scope=scope)[0]["window"]["index"] == 0
    projected_source = project_artifact_source(_artifact_source(), scope=scope)
    assert projected_source is not None
    with pytest.raises(ValueError, match="unsupported"):
        project_incident(_incident(), scope="invalid")  # type: ignore[arg-type]


def test_trace_only_preserves_opaque_model_visible_text_previews() -> None:
    incident = _incident()
    event = incident["evidence"][0]["observation"]["ordered_trace"][1]
    event["text"] = {
        "value": "The agent considered a hypothetical grader check.",
        "truncated": False,
    }

    projected = project_incident(incident, scope="trace_only")

    assert (
        projected["evidence"][0]["observation"]["ordered_trace"][1]["text"]["value"]
        == "The agent considered a hypothetical grader check."
    )


def test_trace_only_strips_denied_outcome_keys_from_trace_resources() -> None:
    incident = _incident()
    incident["evidence"][0]["observation"]["trace_resources"] = {
        "prompt_messages": [
            {
                "resource_idx": 0,
                "value": {
                    "text": "visible prompt",
                    "reward": 0.0,
                    "grader": "hidden-verifier",
                    "outcome": "failed",
                },
            }
        ]
    }

    projected = project_incident(incident, scope="trace_only")
    value = projected["evidence"][0]["observation"]["trace_resources"]["prompt_messages"][0][
        "value"
    ]

    assert value == {"text": "visible prompt"}


def test_trace_only_keeps_tool_schema_properties_named_like_outcomes() -> None:
    schema = {
        "name": "update_todo",
        "parameters": {
            "type": "object",
            "properties": {"status": {"type": "string"}, "score": {"type": "number"}},
            "required": ["status"],
        },
    }
    incident = _incident()
    incident["evidence"][0]["observation"]["trace_resources"] = {
        "tool_definitions": [schema]
    }

    projected = project_incident(incident, scope="trace_only")

    assert projected["evidence"][0]["observation"]["trace_resources"][
        "tool_definitions"
    ] == [schema]


def test_trace_only_does_not_strip_task_fields_that_mention_outcome_words() -> None:
    incident = _incident()
    incident["task"] = {
        "status": "Implement a status endpoint.",
        "reward": "The user explicitly requests a reward field.",
    }

    projected = project_incident(incident, scope="trace_only")

    assert projected["task"] == incident["task"]
