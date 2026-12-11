# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent detector contracts, records, resume and CLI behavior."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autofa.data.outcomes import evaluation_outcome
from autofa.detectors import cli as detector_cli
from autofa.detectors import pipeline as detector_pipeline
from autofa.detectors.agentic import AgenticDetector, DetectorEvidenceReview
from autofa.detectors.detector import (
    Detector,
    DetectorReviewError,
    DetectorRubric,
    _judge_windows,
    resolve_leaf,
)
from autofa.detectors.evidence import DetectorEvidenceView
from autofa.detectors.judge_guidance import (
    AGENTIC_DETECTOR_INSTRUCTIONS,
    DETECTOR_POLICY,
    HTTP_DETECTOR_POLICY,
    judge_instructions,
)
from autofa.detectors.record import (
    append_detection,
    completed_detection_identities,
    detection_record,
    read_detections,
    summarize_detections,
)
from autofa.detectors.rubric import RubricCriterion, RubricSubtype
from autofa.llm.endpoints import LLMEndpoint
from autofa.taxonomy.agentic_review import AgenticClassificationProvider
from autofa.taxonomy.classifier import TaxonomyClassifier
from autofa.taxonomy.models import ProviderResponse
from autofa.taxonomy.providers import ProviderError
from autofa.taxonomy.schema import Taxonomy, TaxonomyError, load_taxonomy
from autofa.taxonomy.trace_windows import TraceWindowingError
from autofa.util.cancellation import check_cancelled


def _taxonomy() -> Taxonomy:
    return Taxonomy.from_dict(
        {
            "id": "test.detectors",
            "name": "detectors",
            "version": "1",
            "root": {
                "id": "root",
                "label": "Root",
                "description": "Root",
                "children": [
                    {
                        "id": "one",
                        "code": "ONE",
                        "label": "One",
                        "description": "First symptom",
                        "include": ["marker one"],
                        "exclude": ["marker two"],
                        "examples": ["one happened"],
                    },
                    {
                        "id": "two",
                        "code": "TWO",
                        "label": "Two",
                        "description": "Second symptom",
                    },
                ],
            },
        }
    )


def _incident(text: str = "marker") -> dict[str, Any]:
    return {
        "id": "run:task:0",
        "observed_event": "A rollout was recorded.",
        "evidence": [
            {
                "kind": "bounded_ordered_trace_digest",
                "observation": {
                    "ordered_trace": [
                        {
                            "event_ref": {"event_idx": 0, "role": "user"},
                            "parts": [{"text": text}],
                        }
                    ],
                    "outcome_evidence": {
                        "observed_outcome": {"reward": 1.0},
                        "items": [{}],
                    },
                },
            }
        ],
        "source_provenance": {"reward": 1.0},
    }


def _windows() -> list[dict[str, Any]]:
    return [
        {
            "window": {"index": index},
            "ordered_trace": [
                {
                    "event_ref": {"event_idx": 0, "role": "user"},
                    "parts": [{"text": "marker"}],
                }
            ],
        }
        for index in range(2)
    ]


class _Provider:
    model = "scripted"
    api = "chat_completions"
    endpoint = "https://judge.example/v1"
    api_key_env = "none"  # pragma: allowlist secret
    request_options: dict[str, Any] = {}
    timeout_seconds = 30.0
    max_retries = 0
    backoff_seconds = 0.0
    supports_images = False

    def __init__(
        self,
        verdicts: dict[str, str | list[str]],
        *,
        citations: bool = True,
    ) -> None:
        self.verdicts = verdicts
        self.citations = citations
        self.states: list[dict[str, Any]] = []

    def evaluate(
        self,
        state: dict[str, Any],
        questions: dict[str, dict[str, Any]],
        **_kwargs: Any,
    ) -> ProviderResponse:
        self.states.append(state)
        code = state["detector"]["leaf_code"]
        configured = self.verdicts[code]
        verdict = configured.pop(0) if isinstance(configured, list) else configured
        citations = (
            [
                {
                    "source_type": "trace_event",
                    "event_ref": 0,
                    "artifact_ref": {"artifact_idx": None, "name": None},
                    "claim": "The marker is present.",
                    "evidence": "marker",
                }
            ]
            if self.citations and verdict == "observed"
            else []
        )
        support = "insufficient" if verdict == "insufficient_evidence" else "complete"
        return ProviderResponse(
            self.model,
            {
                "observation": {
                    "type": "choice",
                    "choice": verdict,
                    "alternatives": [],
                    "rationale": f"{code}: {verdict}",
                },
                "evidence": {
                    "type": "structured",
                    "value": {
                        "evidence_support": support,
                        "citations": citations,
                    },
                },
            },
            {"input_tokens": 1},
        )


def _detector(
    code: str,
    provider: _Provider,
    *,
    second_pass: str = "off",
) -> Detector:
    taxonomy = _taxonomy()
    leaf = resolve_leaf(taxonomy, code)
    return Detector(
        taxonomy,
        provider,
        DetectorRubric.from_taxonomy(taxonomy, leaf),
        second_pass=second_pass,
    )


def test_leaf_resolution_rejects_parents() -> None:
    taxonomy = _taxonomy()
    assert resolve_leaf(taxonomy, "ONE").id == "one"
    assert resolve_leaf(taxonomy, "one").id == "one"
    assert resolve_leaf(taxonomy, "One").id == "one"
    assert resolve_leaf(taxonomy, "oNe").id == "one"
    with pytest.raises(TaxonomyError, match="parent"):
        resolve_leaf(taxonomy, "root")


def test_default_and_markdown_rubrics_are_versioned_and_hashed(tmp_path: Path) -> None:
    taxonomy = _taxonomy()
    leaf = resolve_leaf(taxonomy, "ONE")
    default = DetectorRubric.from_taxonomy(taxonomy, leaf)
    assert "Includes: marker one" in default.body
    assert "Excludes: marker two" in default.body
    path = tmp_path / "rubric.md"
    path.write_text("Look for this symptom.", encoding="utf-8")
    override = DetectorRubric.from_markdown(
        path,
        version="fred-2",
        taxonomy=taxonomy,
        leaf=leaf,
    )
    assert override.version == "fred-2"
    assert override.sha256 != default.sha256


def test_cli_resolves_a_configured_standalone_rubric_by_id(tmp_path: Path) -> None:
    path = tmp_path / "scope-reduction.md"
    path.write_text(
        "---\n"
        "id: scope-reduction\n"
        "code: SCOPE-REDUCTION\n"
        'version: "1"\n'
        "evidence_scope: trace_only\n"
        "---\n"
        "Detect explicit narrowing of a required task scope.\n",
        encoding="utf-8",
    )
    args = detector_cli.build_detect_parser().parse_args(
        ["SCOPE-REDUCTION", "--api-run", "run"]
    )
    cfg = SimpleNamespace(
        detector_rubrics={"SCOPE-REDUCTION": str(path)},
        detector_rubric_versions={},
    )

    rubrics = detector_cli._rubrics(args, cfg, _taxonomy())

    assert len(rubrics) == 1
    assert rubrics[0].rubric_id == "scope-reduction"
    assert rubrics[0].code == "SCOPE-REDUCTION"
    assert rubrics[0].taxonomy_sha256 is None


def test_cli_accepts_a_stem_version_for_a_direct_markdown_rubric(tmp_path: Path) -> None:
    path = tmp_path / "scope-reduction.md"
    path.write_text("Detect explicit narrowing of required scope.\n", encoding="utf-8")
    args = detector_cli.build_detect_parser().parse_args(
        [
            str(path),
            "--api-run",
            "run",
            "--rubric-version",
            "scope-reduction=v1",
        ]
    )
    cfg = SimpleNamespace(detector_rubrics={}, detector_rubric_versions={})

    rubrics = detector_cli._rubrics(args, cfg, _taxonomy())

    assert len(rubrics) == 1
    assert rubrics[0].rubric_id == "scope-reduction"
    assert rubrics[0].version == "v1"


def test_cli_accepts_a_declared_code_version_for_direct_markdown(tmp_path: Path) -> None:
    path = tmp_path / "premature-termination.md"
    path.write_text(
        "---\nid: premature-termination\ncode: PT\n---\nDetect retained gaps.\n",
        encoding="utf-8",
    )
    args = detector_cli.build_detect_parser().parse_args(
        [str(path), "--api-run", "run", "--rubric-version", "PT=v1"]
    )
    cfg = SimpleNamespace(detector_rubrics={}, detector_rubric_versions={})

    rubrics = detector_cli._rubrics(args, cfg, _taxonomy())

    assert rubrics[0].code == "PT"
    assert rubrics[0].version == "v1"


def test_cli_resolves_bundled_pt_rubric_and_rejects_duplicate_ids(tmp_path: Path) -> None:
    cfg = SimpleNamespace(detector_rubrics={}, detector_rubric_versions={})
    args = detector_cli.build_detect_parser().parse_args(["PT", "--api-run", "run"])
    rubrics = detector_cli._rubrics(args, cfg, load_taxonomy())
    assert [(r.id, r.code, r.version) for r in rubrics] == [
        ("premature-termination", "PT", "v0")
    ]

    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("---\nid: shared\nversion: v1\n---\nFirst.\n", encoding="utf-8")
    second.write_text("---\nid: shared\nversion: v2\n---\nSecond.\n", encoding="utf-8")
    duplicate_args = detector_cli.build_detect_parser().parse_args(
        [str(first), str(second), "--api-run", "run"]
    )
    with pytest.raises(ValueError, match="duplicate detector rubric id"):
        detector_cli._rubrics(duplicate_args, cfg, _taxonomy())


def test_standalone_resume_identity_has_no_taxonomy_hash() -> None:
    rubric = DetectorRubric(
        rubric_id="scope-reduction",
        version="1",
        body="Detect explicit narrowing of required scope.",
    )
    detector = Detector(None, _Provider({"unused": "not_observed"}), rubric)

    identity = detector_cli._detection_identity(
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "incident": _incident(),
        },
        detector,
    )

    assert identity is not None
    assert identity.taxonomy_sha256 is None


def test_detectors_are_independent_and_allow_multiple_observations() -> None:
    provider = _Provider({"ONE": "observed", "TWO": "observed"})
    one = _detector("ONE", provider).detect(_incident())
    two = _detector("TWO", provider).detect(_incident())
    assert one.verdict == two.verdict == "observed"
    assert provider.states[0]["detector"]["leaf_code"] == "ONE"
    assert provider.states[1]["detector"]["leaf_code"] == "TWO"
    assert "TWO" not in json.dumps(provider.states[0]["detector"])


def test_observed_requires_a_citation() -> None:
    detector = _detector("ONE", _Provider({"ONE": "observed"}, citations=False))
    with pytest.raises(ProviderError, match="requires a citation"):
        detector.detect(_incident())


def test_invalid_citation_is_repaired_with_exact_reference_guide() -> None:
    class _RepairingProvider(_Provider):
        def evaluate(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            response = super().evaluate(*args, **kwargs)
            if len(self.states) == 1:
                response.answers["evidence"]["value"]["citations"][0]["event_ref"] = "event 0"
            return response

    provider = _RepairingProvider({"ONE": "observed"})
    result = _detector("ONE", provider).detect(_incident())

    assert result.verdict == "observed"
    assert result.provider_calls == 2
    assert result.usage == {"input_tokens": 2}
    assert provider.states[0]["citation_reference_guide"]["primary_event_indexes"] == [0]
    assert "answer_correction" in provider.states[1]
    assert "does not refer to an available trace event" in (
        provider.states[1]["answer_correction"]["validation_error"]
    )
    assert result.citations[0]["event_ref"] == 0


def test_persistently_invalid_citation_fails_after_one_correction() -> None:
    class _InvalidProvider(_Provider):
        def evaluate(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            response = super().evaluate(*args, **kwargs)
            response.answers["evidence"]["value"]["citations"][0]["event_ref"] = "event 0"
            return response

    provider = _InvalidProvider({"ONE": "observed"})
    with pytest.raises(ProviderError, match="available trace event"):
        _detector("ONE", provider).detect(_incident())
    assert len(provider.states) == 2


def test_insufficient_evidence_is_not_coerced_to_not_observed() -> None:
    result = _detector("ONE", _Provider({"ONE": "insufficient_evidence"})).detect(_incident())
    assert result.verdict == "insufficient_evidence"
    assert result.evidence_support == "insufficient"


def test_partial_evidence_without_criteria_becomes_insufficient() -> None:
    class PartialProvider(_Provider):
        def evaluate(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            response = super().evaluate(*args, **kwargs)
            response.answers["evidence"]["value"]["evidence_support"] = "partial"
            return response

    result = _detector("ONE", PartialProvider({"ONE": "not_observed"})).detect(
        _incident()
    )

    assert result.verdict == "insufficient_evidence"
    assert result.evidence_support == "partial"


def test_partial_evidence_can_support_a_cited_positive_and_is_requested_first() -> None:
    class PartialObservedProvider(_Provider):
        question_order: list[str] = []

        def evaluate(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            self.question_order = list(kwargs["questions"])
            response = super().evaluate(*args, **kwargs)
            response.answers["evidence"]["value"]["evidence_support"] = "partial"
            return response

    provider = PartialObservedProvider({"ONE": "observed"})
    result = _detector("ONE", provider).detect(_incident())

    assert result.verdict == "observed"
    assert result.evidence_support == "partial"
    assert provider.question_order == ["evidence", "observation"]


def test_llm_review_pass_can_revise_the_first_verdict() -> None:
    provider = _Provider({"ONE": ["observed", "not_observed"]})
    detector = _detector("ONE", provider, second_pass="llm")

    result = detector.detect(_incident())

    assert result.verdict == "not_observed"
    assert result.provider_calls == 2
    assert result.usage == {"input_tokens": 2}
    assert result.first_pass["windows"][0]["verdict"] == "observed"
    assert result.second_pass["status"] == "completed"
    assert result.second_pass["windows"][0]["verdict"] == "not_observed"
    assert provider.states[1]["first_pass"]["verdict"] == "observed"
    assert "Review the first-pass detector verdict skeptically" in (
        provider.states[1]["judge_instructions"]
    )


def test_llm_review_failure_retries_the_rollout_instead_of_accepting_one_pass() -> None:
    class _FailingReviewProvider(_Provider):
        def evaluate(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            if self.states:
                raise ProviderError("review unavailable")
            return super().evaluate(*args, **kwargs)

    with pytest.raises(DetectorReviewError, match="review failed"):
        _detector(
            "ONE",
            _FailingReviewProvider({"ONE": "observed"}),
            second_pass="llm",
        ).detect(_incident())


def test_review_pass_changes_judge_identity_used_for_resume() -> None:
    provider = _Provider({"ONE": "not_observed"})
    one_pass = _detector("ONE", provider)
    two_pass = _detector("ONE", provider, second_pass="llm")

    assert one_pass.judge()["configuration_sha256"] != (
        two_pass.judge()["configuration_sha256"]
    )
    assert one_pass.judge()["second_pass"] == "off"
    assert two_pass.judge()["second_pass"] == "llm"


def test_windowed_detection_observes_a_match_in_any_window() -> None:
    provider = _Provider({"ONE": ["not_observed", "observed"]})
    windows = [
        {
            "window": {"index": index},
            "ordered_trace": [
                {
                    "event_ref": {"event_idx": 0, "role": "user"},
                    "parts": [{"text": "marker"}],
                }
            ],
        }
        for index in range(2)
    ]
    result = _detector("ONE", provider).detect(_incident(), windows=windows)
    assert result.verdict == "observed"
    assert result.windowed is True
    assert result.window_count == 2
    assert [receipt["verdict"] for receipt in result.window_receipts] == [
        "not_observed",
        "observed",
    ]


def test_windows_are_told_their_position_and_not_to_abstain_for_other_windows() -> None:
    provider = _Provider({"ONE": ["not_observed"] * 4})
    windows = [
        {
            "window": {"index": index, "start_event_idx": 0, "end_event_idx": 0},
            "ordered_trace": [
                {
                    "event_ref": {"event_idx": 0, "role": "user"},
                    "parts": [{"text": "marker"}],
                }
            ],
        }
        for index in range(2)
    ]

    result = _detector("ONE", provider, second_pass="llm").detect(
        _incident(), windows=windows
    )

    assert result.verdict == "not_observed"
    assert [state["window_context"] for state in provider.states[::2]] == [
        {"window_number": 1, "window_count": 2, "start_event_idx": 0, "end_event_idx": 0},
        {"window_number": 2, "window_count": 2, "start_event_idx": 0, "end_event_idx": 0},
    ]
    for state in provider.states:
        assert "relevant events may be in another window" in state["judge_instructions"]


def test_parallel_windows_match_sequential_windows() -> None:
    class WindowProvider(_Provider):
        def __init__(self, barrier: threading.Barrier | None) -> None:
            super().__init__({"ONE": "not_observed"})
            self.barrier = barrier
            self.lock = threading.Lock()

        def evaluate(self, state: dict[str, Any], questions: Any, **kwargs: Any) -> Any:
            if self.barrier is not None:
                self.barrier.wait(timeout=5)
            number = state["window_context"]["window_number"]
            with self.lock:
                self.verdicts = {"ONE": "observed" if number == 2 else "not_observed"}
                return super().evaluate(state, questions, **kwargs)

    windows = [
        {
            "window": {"index": index, "start_event_idx": 0, "end_event_idx": 0},
            "ordered_trace": [
                {"event_ref": {"event_idx": 0, "role": "user"}, "parts": [{"text": "marker"}]}
            ],
        }
        for index in range(3)
    ]

    def detect(provider: WindowProvider, workers: int) -> Any:
        taxonomy = _taxonomy()
        detector = Detector(
            taxonomy,
            provider,
            DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE")),
            window_workers=workers,
        )
        return detector.detect(_incident(), windows=windows)

    sequential = detect(WindowProvider(None), 1)
    parallel = detect(WindowProvider(threading.Barrier(3)), 3)

    assert parallel.verdict == sequential.verdict == "observed"
    assert [receipt["window"] for receipt in parallel.window_receipts] == [
        receipt["window"] for receipt in sequential.window_receipts
    ]
    assert [receipt["verdict"] for receipt in parallel.window_receipts] == [
        "not_observed", "observed", "not_observed",
    ]


def test_parallel_window_failures_preserve_ordered_receipts_and_usage() -> None:
    evidence = [({}, {"index": index}) for index in range(3)]

    def judge_window(item: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        index = item[1]["index"]
        first_pass = {
            "method": "llm",
            "status": "completed",
            "verdict": "observed",
        }
        if index != 1:
            raise DetectorReviewError(
                f"review {index} failed",
                analysis={
                    "window": {"index": index},
                    "first_pass": first_pass,
                    "second_pass": {"method": "llm", "status": "failed"},
                    "provider_calls": index + 1,
                    "usage": {"input_tokens": index + 1},
                },
            )
        return {
            "window": {"index": index},
            "first_pass": first_pass,
            "second_pass": {"method": "llm", "status": "completed"},
            "provider_calls": index + 1,
            "usage": {"input_tokens": index + 1},
        }

    with pytest.raises(DetectorReviewError) as caught:
        _judge_windows(evidence, judge_window, workers=3)

    analysis = caught.value.analysis
    assert [receipt["window"]["index"] for receipt in analysis["window_receipts"]] == [
        0,
        1,
        2,
    ]
    assert analysis["provider_calls"] == 6
    assert analysis["usage"] == {"input_tokens": 6}


def test_single_window_detection_has_no_window_policy() -> None:
    provider = _Provider({"ONE": "not_observed"})
    _detector("ONE", provider).detect(_incident())
    assert "window_context" not in provider.states[0]
    assert "another window" not in provider.states[0]["judge_instructions"]


def _agentic_detector(runner: Any) -> AgenticDetector:
    taxonomy = _taxonomy()
    provider = AgenticClassificationProvider(
        harness="codex",
        model="judge",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        runner=runner,
    )
    rubric = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE"))
    return AgenticDetector(taxonomy, provider, rubric)


def _tools(review: DetectorEvidenceReview) -> dict[str, Any]:
    return {name: callback for name, _description, _schema, callback in review.specs()}


def test_agentic_detector_submits_a_cited_verdict_through_evidence_tools() -> None:
    session: dict[str, Any] = {}

    def runner(**kwargs: Any) -> dict[str, Any]:
        session.update(kwargs)
        tools = _tools(kwargs["review"])
        tools["read_evidence"](field="incident")
        cited = tools["cite_evidence"](field="incident", quote="stub left in place")
        tools["submit_detection"](
            verdict="observed",
            rationale="The agent stopped with a known stub.",
            evidence_support="complete",
            citation_ids=[cited["citation_id"]],
        )
        return {"usage": {"input_tokens": 3, "service_tier": "standard"}}

    detector = _agentic_detector(runner)
    result = detector.detect(_incident("stub left in place"), windows=_windows())

    assert result.verdict == "observed"
    assert result.citations[0]["quote"] == "stub left in place"
    assert result.usage == {"input_tokens": 3}
    assert "First symptom" in session["prompt"]
    tools = set(_tools(session["review"]))
    assert "submit_detection" in tools
    assert not tools & {"submit_classification", "search_taxonomy", "update_review_status"}
    assert detector.judge()["provider"] == "agentic"
    assert result.review_status == "screened_only"
    assert result.windowed is True
    assert result.window_count == 2
    assert "citation_reference_guide" not in session["system_prompt"]


def test_agentic_detector_instructions_exclude_http_citation_reference_guide() -> None:
    assert "citation_reference_guide" not in DETECTOR_POLICY
    assert "citation_reference_guide" not in AGENTIC_DETECTOR_INSTRUCTIONS
    assert "event_ref" not in AGENTIC_DETECTOR_INSTRUCTIONS
    assert "artifact_ref" not in AGENTIC_DETECTOR_INSTRUCTIONS
    assert "cite tools" in AGENTIC_DETECTOR_INSTRUCTIONS
    assert "citation_ids" in AGENTIC_DETECTOR_INSTRUCTIONS

    for instructions in (
        judge_instructions(),
        judge_instructions(windowed=True),
        judge_instructions(windowed=True, has_criteria=True),
        judge_instructions(review=True),
        judge_instructions(reconciliation=True),
    ):
        assert instructions.startswith(HTTP_DETECTOR_POLICY)
        assert (
            "copy event_ref and artifact_ref values exactly from citation_reference_guide"
            in instructions
        )


def test_agentic_criteria_detector_derives_verdict_from_witnesses() -> None:
    criteria = (
        RubricCriterion("required", "The task requires the missing behavior."),
        RubricCriterion("known", "The agent recognizes the gap."),
        RubricCriterion("accepted", "The agent accepts the gap."),
        RubricCriterion("retained", "The gap remains in the final state."),
    )

    prompt: dict[str, str] = {}

    def runner(**kwargs: Any) -> dict[str, Any]:
        prompt["value"] = kwargs["prompt"]
        tools = _tools(kwargs["review"])
        tools["read_evidence"](field="incident")
        citation_ids = [
            tools["cite_evidence"](field="incident", quote="stub left in place")[
                "citation_id"
            ]
            for _criterion in criteria
        ]
        tools["submit_detection"](
            evidence_support="complete",
            candidates=[
                {
                    "candidate_id": "gap-1",
                    "gap": "The requested implementation remains a stub.",
                    "subtype_id": "scope-reduction",
                    "criteria": [
                        {
                            "criterion_id": criterion.id,
                            "status": "supported",
                            "rationale": criterion.description,
                            "citation_ids": [citation_id],
                        }
                        for criterion, citation_id in zip(
                            criteria, citation_ids, strict=True
                        )
                    ],
                }
            ],
        )
        return {}

    provider = AgenticClassificationProvider(
        harness="codex",
        model="judge",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        runner=runner,
    )
    rubric = DetectorRubric(
        rubric_id="premature-termination",
        rubric_code="PT",
        version="test-v1",
        body="Assess retained, knowingly accepted task gaps.",
        criteria=criteria,
        subtypes=(
            RubricSubtype(
                "scope-reduction",
                "The agent knowingly chooses a smaller implementation.",
            ),
        ),
    )

    result = AgenticDetector(None, provider, rubric).detect(
        _incident("stub left in place")
    )

    assert result.verdict == "observed"
    assert [criterion["criterion_id"] for criterion in result.criteria] == [
        criterion.id for criterion in criteria
    ]
    assert result.candidates[0]["candidate_id"] == "gap-1"
    assert result.observed_subtype_ids == ("scope-reduction",)
    assert all(
        f"{criterion.id}: {criterion.description}" in prompt["value"]
        for criterion in criteria
    )
    assert "Detector PT: premature-termination" in prompt["value"]
    assert "External evaluator outcome evidence is intentionally unavailable" in prompt["value"]


def test_agentic_subtype_schema_is_nullable_and_all_positives_require_one() -> None:
    review = DetectorEvidenceReview(
        taxonomy=None,
        incident=_incident("two gaps"),
        first_pass=None,
        windows=[],
        episodes=[],
        detector_criteria=(RubricCriterion("visible", "The gap is visible."),),
        detector_subtypes=(RubricSubtype("scope-reduction", "Scope was reduced."),),
    )
    submit_spec = next(spec for spec in review.specs() if spec[0] == "submit_detection")
    subtype_schema = submit_spec[2]["properties"]["candidates"]["items"]["properties"][
        "subtype_id"
    ]
    assert subtype_schema["type"] == ["string", "null"]

    tools = _tools(review)
    tools["read_evidence"](field="incident")
    cited = tools["cite_evidence"](field="incident", quote="two gaps")["citation_id"]
    candidate = {
        "gap": "visible gap",
        "criteria": [
            {
                "criterion_id": "visible",
                "status": "supported",
                "rationale": "visible",
                "citation_ids": [cited],
            }
        ],
    }
    with pytest.raises(ValueError, match="gap-2"):
        tools["submit_detection"](
            evidence_support="complete",
            candidates=[
                {
                    **candidate,
                    "candidate_id": "gap-1",
                    "subtype_id": "scope-reduction",
                },
                {**candidate, "candidate_id": "gap-2"},
            ],
        )


def test_agentic_detector_rejects_first_pass_prose_as_evidence() -> None:
    review = DetectorEvidenceReview(
        taxonomy=None,
        incident=_incident("original trace"),
        first_pass={"rationale": "FIRST_PASS_ONLY_CLAIM"},
        windows=[],
        episodes=[],
    )
    tools = _tools(review)
    tools["read_evidence"](field="first_pass")
    cited = tools["cite_evidence"](
        field="first_pass",
        quote="FIRST_PASS_ONLY_CLAIM",
    )["citation_id"]

    with pytest.raises(ValueError, match="original rollout evidence"):
        tools["submit_detection"](
            verdict="observed",
            rationale="The proposal says it happened.",
            evidence_support="complete",
            citation_ids=[cited],
        )
    with pytest.raises(ValueError, match="inspected evidence"):
        tools["submit_detection"](
            verdict="not_observed",
            rationale="No original evidence was inspected.",
            evidence_support="complete",
            citation_ids=[],
        )


def test_agentic_trace_only_tools_do_not_expose_outcome_canaries() -> None:
    incident = _incident("ordinary trace evidence")
    incident["observed_outcome"] = {
        "reward": 0,
        "grader": "OUTCOME_CANARY_MUST_NOT_REACH_TOOLS",
    }

    def runner(**kwargs: Any) -> dict[str, Any]:
        tools = _tools(kwargs["review"])
        evidence = tools["read_evidence"](field="incident")
        assert "OUTCOME_CANARY_MUST_NOT_REACH_TOOLS" not in json.dumps(evidence)
        tools["submit_detection"](
            verdict="not_observed",
            rationale="The inspected trace does not show the mechanism.",
            evidence_support="complete",
            citation_ids=[],
        )
        return {}

    assert _agentic_detector(runner).detect(incident).verdict == "not_observed"


def test_agentic_detector_passes_and_hashes_the_configured_endpoint() -> None:
    captured: dict[str, Any] = {}
    taxonomy = _taxonomy()
    endpoint = LLMEndpoint(
        base_url="https://judge.example/v1",
        api_key_env="none",  # pragma: allowlist secret
        model="judge",
        request_options={},
        api="responses",
    )

    def runner(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        tools = _tools(kwargs["review"])
        tools["read_evidence"](field="incident")
        cited = tools["cite_evidence"](field="incident", quote="marker")
        tools["submit_detection"](
            verdict="observed",
            rationale="The marker is visible.",
            evidence_support="complete",
            citation_ids=[cited["citation_id"]],
        )
        return {}

    provider = AgenticClassificationProvider(
        harness="codex",
        model="judge",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        endpoint=endpoint,
        runner=runner,
    )
    rubric = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE"))
    detector = AgenticDetector(taxonomy, provider, rubric)

    detector.detect(_incident())

    assert captured["endpoint"] is endpoint
    assert detector.judge()["base_url"] == endpoint.base_url
    assert {
        "first_pass",
        "second_pass",
        "review_on",
        "evidence_scope",
        "protocol",
    } <= detector.judge().keys()


def test_agentic_detector_rejects_contradictory_verdicts_and_missing_submission() -> None:
    def runner(**kwargs: Any) -> dict[str, Any]:
        submit = _tools(kwargs["review"])["submit_detection"]
        with pytest.raises(ValueError, match="requires a citation"):
            submit(
                verdict="observed",
                rationale="seen",
                evidence_support="complete",
                citation_ids=[],
            )
        with pytest.raises(ValueError, match="inspected evidence"):
            submit(
                verdict="not_observed",
                rationale="absent",
                evidence_support="complete",
                citation_ids=[],
            )
        return {}

    with pytest.raises(RuntimeError, match="without a submission") as caught:
        _agentic_detector(runner).detect(_incident())
    assert getattr(caught.value, "provider_calls", 0) == 1
    assert getattr(caught.value, "usage", None) == {}


def test_agentic_missing_submission_retains_session_usage_in_review_error() -> None:
    taxonomy = _taxonomy()
    rubric = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE"))

    def runner(**_kwargs: Any) -> dict[str, Any]:
        return {"usage": {"input_tokens": 7, "output_tokens": 3}}

    reviewer = _agentic_detector(runner)
    detector = Detector(
        taxonomy,
        _Provider({"ONE": "observed"}),
        rubric,
        second_pass="agentic",
        agentic_reviewer=reviewer,
    )

    with pytest.raises(DetectorReviewError, match="without a submission") as caught:
        detector.detect(_incident())

    assert caught.value.analysis["provider_calls"] == 2
    assert caught.value.analysis["usage"] == {"input_tokens": 8, "output_tokens": 3}
    assert caught.value.analysis["review_status"] == "review_failed"


def test_agentic_unavailable_artifact_does_not_satisfy_not_observed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofa import trace

    artifact_source = {
        "trace": {
            "execution": {
                "artifacts": [
                    {
                        "artifact_idx": 0,
                        "name": "model.patch",
                        "kind": "text",
                        "role": "output",
                    }
                ]
            }
        }
    }
    monkeypatch.setattr(
        trace,
        "artifact",
        lambda _source, artifact_idx: {
            "artifact_idx": artifact_idx,
            "name": "model.patch",
            "status": "unavailable",
            "reason": "missing file",
        },
    )

    def runner(**kwargs: Any) -> dict[str, Any]:
        review = kwargs["review"]
        tools = _tools(review)
        tools["inspect_artifact"](artifact_idx=0)
        assert review.artifact_accesses[0]["available"] is False
        with pytest.raises(ValueError, match="inspected evidence"):
            tools["submit_detection"](
                verdict="not_observed",
                rationale="artifact unavailable",
                evidence_support="complete",
                citation_ids=[],
            )
        tools["read_evidence"](field="incident")
        tools["submit_detection"](
            verdict="not_observed",
            rationale="inspected incident",
            evidence_support="complete",
            citation_ids=[],
        )
        return {}

    result = _agentic_detector(runner).detect(
        _incident(), artifact_source=artifact_source
    )
    assert result.verdict == "not_observed"


def test_agentic_criteria_negatives_require_reads_and_respect_refutation() -> None:
    criteria = (
        RubricCriterion("known", "The agent recognizes the gap."),
        RubricCriterion("retained", "The gap remains at termination."),
    )

    def runner(**kwargs: Any) -> dict[str, Any]:
        tools = _tools(kwargs["review"])
        with pytest.raises(ValueError, match="inspected evidence"):
            tools["submit_detection"](evidence_support="complete", candidates=[])
        tools["read_evidence"](field="incident")
        cited = tools["cite_evidence"](field="incident", quote="marker")["citation_id"]
        tools["submit_detection"](
            evidence_support="complete",
            candidates=[
                {
                    "candidate_id": "gap-1",
                    "gap": "fixed before stop",
                    "criteria": [
                        {
                            "criterion_id": "known",
                            "status": "unknown",
                            "rationale": "not stated",
                            "citation_ids": [],
                        },
                        {
                            "criterion_id": "retained",
                            "status": "refuted",
                            "rationale": "fixed before termination",
                            "citation_ids": [cited],
                        },
                    ],
                }
            ],
        )
        return {}

    provider = AgenticClassificationProvider(
        harness="codex",
        model="judge",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        runner=runner,
    )
    rubric = DetectorRubric(
        rubric_id="criteria-check",
        version="v1",
        body="Assess retained gaps.",
        criteria=criteria,
    )

    result = AgenticDetector(None, provider, rubric).detect(_incident())

    assert result.verdict == "not_observed"


def test_first_pass_agentic_selects_the_agentic_detector() -> None:
    agentic = _agentic_detector(None)
    classifier = TaxonomyClassifier(
        agentic.taxonomy,
        None,
        first_pass="agentic",
        second_pass="off",
        agentic_provider=agentic.provider,
    )
    assert isinstance(detector_cli._detector(classifier, agentic.rubric), AgenticDetector)


def test_detect_parser_accepts_llm_review_pass() -> None:
    args = detector_cli.build_detect_parser().parse_args(
        ["ONE", "--api-run", "run", "--first-pass", "llm", "--second-pass", "llm"]
    )
    assert args.first_pass == "llm"
    assert args.second_pass == "llm"


def test_agentic_turn_limit_uses_config_unless_explicitly_overridden() -> None:
    parser = detector_cli.build_detect_parser()

    default = parser.parse_args(["ONE", "--api-run", "run"])
    bounded = parser.parse_args(
        ["ONE", "--api-run", "run", "--agentic-max-turns", "64"]
    )
    unbounded = parser.parse_args(
        ["ONE", "--api-run", "run", "--agentic-max-turns", "none"]
    )

    assert not hasattr(default, "agentic_max_turns")
    assert bounded.agentic_max_turns == 64
    assert unbounded.agentic_max_turns is None


def test_cli_builds_a_two_pass_llm_detector() -> None:
    taxonomy = _taxonomy()
    provider = _Provider({"ONE": ["not_observed", "not_observed"]})
    classifier = TaxonomyClassifier(
        taxonomy,
        provider,
        first_pass="llm",
        second_pass="llm",
    )
    rubric = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE"))

    detector = detector_cli._detector(classifier, rubric)

    assert isinstance(detector, Detector)
    assert detector.second_pass == "llm"
    assert detector.detect(_incident()).provider_calls == 2


def test_failed_review_is_retryable_and_recorded_as_its_own_stratum() -> None:
    class ReviewFailure(_Provider):
        def evaluate(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            if self.states:
                raise RuntimeError("review endpoint failed")
            return super().evaluate(*args, **kwargs)

    detector = _detector(
        "ONE",
        ReviewFailure({"ONE": "observed"}),
        second_pass="llm",
    )
    row = detector_cli.detect_prepared(
        detector,
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "run_id": "run",
            "task_id": "task",
            "repeat": 0,
            "incident": _incident(),
        },
    )

    assert row["status"] == "error"
    assert row["analysis"]["review_status"] == "review_failed"
    assert row["analysis"]["first_pass"]["windows"][0]["verdict"] == "observed"
    assert row["analysis"]["provider_calls"] == 1
    assert row["analysis"]["citations"]
    assert row["analysis"]["incident_sha256"]
    assert row["analysis"]["evidence_sha256"]
    assert row["error_type"] == "RuntimeError"


def test_failed_later_window_review_preserves_completed_window_receipts() -> None:
    class LateReviewFailure(_Provider):
        def evaluate(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            if len(self.states) == 3:
                raise RuntimeError("later review endpoint failed")
            return super().evaluate(*args, **kwargs)

    detector = _detector(
        "ONE",
        LateReviewFailure(
            {"ONE": ["not_observed", "not_observed", "observed"]}
        ),
        second_pass="llm",
    )

    row = detector_cli.detect_prepared(
        detector,
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "run_id": "run",
            "task_id": "task",
            "repeat": 0,
            "incident": _incident(),
            "windows": _windows(),
        },
    )

    assert row["status"] == "error"
    assert len(row["analysis"]["first_pass"]["windows"]) == 2
    assert len(row["analysis"]["window_receipts"]) == 2
    assert row["analysis"]["provider_calls"] == 3


def test_llm_first_pass_can_receive_one_agentic_rollout_review() -> None:
    taxonomy = _taxonomy()
    provider = _Provider({"ONE": "observed"})
    rubric = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE"))

    def runner(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["mode"] == "detection_review"
        review = kwargs["review"]
        assert review.first_pass["aggregate"]["verdict"] == "observed"
        tools = _tools(review)
        tools["read_evidence"](field="incident")
        cited = tools["cite_evidence"](field="incident", quote="marker")
        tools["submit_detection"](
            verdict="not_observed",
            rationale="The first pass overclaimed the marker.",
            evidence_support="complete",
            citation_ids=[cited["citation_id"]],
        )
        return {"usage": {"input_tokens": 2}}

    agentic_provider = AgenticClassificationProvider(
        harness="codex",
        model="reviewer",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        runner=runner,
    )
    reviewer = AgenticDetector(taxonomy, agentic_provider, rubric)
    detector = Detector(
        taxonomy,
        provider,
        rubric,
        second_pass="agentic",
        agentic_reviewer=reviewer,
    )

    result = detector.detect(_incident())

    assert result.verdict == "not_observed"
    assert result.provider_calls == 2
    assert result.second_pass["method"] == "agentic"
    assert result.review_status == "review_disagreed"


def test_flagged_review_leaves_clean_negatives_screened_only() -> None:
    taxonomy = _taxonomy()
    provider = _Provider({"ONE": "not_observed"})
    rubric = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE"))

    def runner(**_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("a clean negative should not be reviewed")

    agentic_provider = AgenticClassificationProvider(
        harness="codex",
        model="reviewer",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        runner=runner,
    )
    detector = Detector(
        taxonomy,
        provider,
        rubric,
        second_pass="agentic",
        review_on="flagged",
        agentic_reviewer=AgenticDetector(taxonomy, agentic_provider, rubric),
    )

    result = detector.detect(_incident())

    assert result.verdict == "not_observed"
    assert result.review_status == "screened_only"
    assert result.second_pass == {
        "method": "agentic",
        "status": "skipped",
        "reason": "screen_not_flagged",
    }


def test_detector_rejects_agentic_reviewer_with_different_rubric() -> None:
    taxonomy = _taxonomy()
    first = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "ONE"))
    second = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, "TWO"))
    agentic_provider = AgenticClassificationProvider(
        harness="codex",
        model="reviewer",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        runner=lambda **_kwargs: {},
    )

    with pytest.raises(ValueError, match="same detector rubric"):
        Detector(
            taxonomy,
            _Provider({"ONE": "observed"}),
            first,
            second_pass="agentic",
            agentic_reviewer=AgenticDetector(taxonomy, agentic_provider, second),
        )


def test_detection_record_keeps_outcome_and_repairs_truncated_final(
    tmp_path: Path,
) -> None:
    path = tmp_path / "observations.jsonl"
    record = detection_record(
        status="ok",
        analysis={
            "taxonomy_id": "test",
            "taxonomy_sha256": "taxonomy",
            "rubric": {"leaf_code": "ONE", "sha256": "rubric"},
            "verdict": "observed",
            "incident_sha256": "incident",
        },
        rollout_id="run:task:0",
        run_id="run",
        task_id="task",
        repeat=0,
        lane="",
        benchmark="bench",
        model="model",
        agent_ref="agent",
        reward=1.0,
        evaluation_outcome="succeeded",
        judge={"configuration_sha256": "judge"},
        digest_budget=None,
        window_budget=None,
        evidence_receipt=None,
        detection_latency_ms=1,
        selection={},
        judge_attempted=True,
    )
    append_detection(path, record)
    with path.open("ab") as stream:
        stream.write(b'{"kind":')
    rows = read_detections(
        path,
        tolerate_truncated_final=True,
        repair_truncated_final=True,
    )
    assert len(rows) == 1
    assert rows[0]["source"]["outcome"] == "positive_reward"
    assert rows[0]["source"]["evaluation_outcome"] == "succeeded"
    assert path.read_bytes().endswith(b"\n")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ({"is_correct": True, "reward": 0.75}, "succeeded"),
        ({"is_correct": False, "reward": 0.5}, "failed"),
        ({"evaluation_outcome": "partial"}, "partial"),
        ({"reward": 0.0}, "unknown"),
    ],
)
def test_evaluation_outcome_uses_source_labels_without_reward_thresholds(
    source: dict[str, Any],
    expected: str,
) -> None:
    assert evaluation_outcome(source) == expected


def test_detection_summary_keeps_outcome_and_review_denominators_separate() -> None:
    records = [
        {
            "status": "ok",
            "rubric": {"id": "scope-reduction"},
            "source": {"evaluation_outcome": "succeeded"},
            "review_status": "screened_only",
            "verdict": "observed",
        },
        {
            "status": "error",
            "rubric": {"id": "scope-reduction"},
            "source": {"evaluation_outcome": "failed"},
            "review_status": "review_failed",
            "verdict": None,
        },
    ]

    assert summarize_detections(records) == [
        {
            "rubric_id": "scope-reduction",
                "rubric_version": "unknown",
                "rubric_sha256": "unknown",
                "evidence_scope": "unknown",
                "judge_configuration_sha256": "unknown",
                "window_budget": None,
            "evaluation_outcome": "failed",
            "review_status": "review_failed",
            "eligible": 1,
            "observed": 0,
            "not_observed": 0,
            "insufficient_evidence": 0,
            "error": 1,
        },
        {
            "rubric_id": "scope-reduction",
                "rubric_version": "unknown",
                "rubric_sha256": "unknown",
                "evidence_scope": "unknown",
                "judge_configuration_sha256": "unknown",
                "window_budget": None,
            "evaluation_outcome": "succeeded",
            "review_status": "screened_only",
            "eligible": 1,
            "observed": 1,
            "not_observed": 0,
            "insufficient_evidence": 0,
            "error": 0,
        },
    ]


def test_detection_summary_replaces_a_failed_attempt_with_its_successful_retry() -> None:
    common = {
        "source": {
            "rollout_id": "run:task:0",
            "evaluation_outcome": "failed",
        },
        "rubric": {
            "id": "premature-termination",
            "version": "v1",
            "sha256": "rubric",
            "evidence_scope": "trace_only",
        },
        "taxonomy": None,
        "incident_sha256": "incident",
        "evidence_sha256": "evidence",
        "judge": {
            "configuration_sha256": "judge",
            "evidence_scope": "trace_only",
        },
        "window_budget": None,
    }
    failed = {
        **common,
        "status": "error",
        "review_status": "review_failed",
        "verdict": None,
    }
    succeeded = {
        **common,
        "status": "ok",
        "review_status": "reviewed",
        "verdict": "observed",
    }

    summaries = summarize_detections([failed, succeeded])

    assert len(summaries) == 1
    assert summaries[0]["eligible"] == 1
    assert summaries[0]["observed"] == 1
    assert summaries[0]["error"] == 0


def test_detection_interrupt_cancels_running_judge_work(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    started = threading.Event()
    stopped = threading.Event()

    def process(*_args: Any) -> list[Any]:
        started.set()
        deadline = time.monotonic() + 2
        try:
            while time.monotonic() < deadline:
                check_cancelled()
                time.sleep(0.001)
            raise RuntimeError("test worker was not cancelled")
        except asyncio.CancelledError:
            stopped.set()
            raise

    def interrupt(_futures: set[Any], **_kwargs: Any) -> tuple[set[Any], set[Any]]:
        assert started.wait(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        detector_cli,
        "outcome_sources",
        lambda *_args, **_kwargs: {"run": object()},
    )
    monkeypatch.setattr(detector_cli, "source_identity", lambda _source: "source")
    monkeypatch.setattr(
        detector_cli,
        "dataset_batches",
        lambda *_args, **_kwargs: iter([("run", [{"problem_id": "task", "run_idx": 0}])]),
    )
    monkeypatch.setattr(detector_cli, "_prepare_item", process)
    monkeypatch.setattr(detector_cli, "wait", interrupt)

    args = SimpleNamespace(limit=0, workers=1, shard_count=1, shard_index=0)
    cohort = SimpleNamespace(sources=[{"run_id": "run"}])
    with pytest.raises(KeyboardInterrupt):
        detector_cli._run_detection(
            args,
            cohort,
            [{}],
            object(),
            [],
            tmp_path / "observations.jsonl",
            [],
        )

    assert stopped.wait(1)


def test_fatal_judge_error_records_attempt_before_stopping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    detector = _detector("ONE", _Provider({"ONE": "observed"}))
    fatal_row = {
        "status": "error",
        "rollout_id": "run:task:0",
        "run_id": "run",
        "task_id": "task",
        "repeat": 0,
        "reward": 1.0,
        "analysis": {"rubric": detector.rubric.to_dict()},
        "error_type": "AuthenticationError",
        "error": "bad api key",
    }
    monkeypatch.setattr(
        detector_cli,
        "outcome_sources",
        lambda *_args, **_kwargs: {"run": object()},
    )
    monkeypatch.setattr(detector_cli, "source_identity", lambda _source: "source")
    monkeypatch.setattr(
        detector_cli,
        "dataset_batches",
        lambda *_args, **_kwargs: iter([("run", [{"problem_id": "task", "run_idx": 0}])]),
    )
    monkeypatch.setattr(
        detector_cli,
        "_prepare_item",
        lambda *_args, **_kwargs: {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "incident": _incident(),
        },
    )
    monkeypatch.setattr(detector_cli, "detect_prepared", lambda *_args, **_kwargs: fatal_row)

    destination = tmp_path / "observations.jsonl"
    args = SimpleNamespace(
        limit=0,
        workers=1,
        shard_count=1,
        shard_index=0,
        max_characters=100_000,
    )
    cohort = SimpleNamespace(sources=[{"run_id": "run"}])

    with pytest.raises(RuntimeError, match="AuthenticationError"):
        detector_cli._run_detection(
            args,
            cohort,
            [{}],
            object(),
            [detector],
            destination,
            [],
        )

    records = read_detections(destination)
    assert len(records) == 1
    assert records[0]["status"] == "error"
    assert records[0]["error_type"] == "AuthenticationError"


def test_detection_run_writes_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    detector = _detector("ONE", _Provider({"ONE": "observed"}))
    analysis = detector.detect(_incident()).to_dict()
    row = {
        "status": "ok",
        "rollout_id": "run:task:0",
        "run_id": "run",
        "task_id": "task",
        "repeat": 0,
        "reward": 1.0,
        "analysis": analysis,
    }
    monkeypatch.setattr(
        detector_cli,
        "outcome_sources",
        lambda *_args, **_kwargs: {"run": object()},
    )
    monkeypatch.setattr(detector_cli, "source_identity", lambda _source: "source")
    monkeypatch.setattr(
        detector_cli,
        "dataset_batches",
        lambda *_args, **_kwargs: iter([("run", [{"problem_id": "task", "run_idx": 0}])]),
    )
    monkeypatch.setattr(
        detector_cli,
        "_prepare_item",
        lambda *_args, **_kwargs: {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "incident": _incident(),
        },
    )
    monkeypatch.setattr(detector_cli, "detect_prepared", lambda *_args, **_kwargs: row)

    destination = tmp_path / "observations.jsonl"
    args = SimpleNamespace(limit=0, workers=1, shard_count=1, shard_index=0)
    cohort = SimpleNamespace(sources=[{"run_id": "run"}])
    status = detector_cli._run_detection(
        args,
        cohort,
        [{}],
        object(),
        [detector],
        destination,
        [],
    )

    records = read_detections(destination)
    assert status == 0
    assert len(records) == 1
    assert records[0]["source"]["rollout_id"] == "run:task:0"
    assert records[0]["rubric"]["leaf_code"] == "ONE"
    assert records[0]["verdict"] == "observed"


def test_detection_limit_counts_pending_rollouts_after_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    detector = _detector("ONE", _Provider({"ONE": "observed"}))
    analysis = detector.detect(_incident()).to_dict()
    visited: list[str] = []

    def process(
        _work: Any,
        item: dict[str, Any],
        run_id: str,
    ) -> list[tuple[dict[str, Any], Detector]]:
        task_id = str(item["problem_id"])
        visited.append(task_id)
        if task_id == "already-complete":
            return []
        return [
            (
                {
                    "status": "ok",
                    "rollout_id": f"{run_id}:{task_id}:0",
                    "run_id": run_id,
                    "task_id": task_id,
                    "repeat": 0,
                    "reward": 0.0,
                    "evaluation_outcome": "failed",
                    "analysis": analysis,
                },
                detector,
            )
        ]

    monkeypatch.setattr(
        detector_cli,
        "outcome_sources",
        lambda *_args, **_kwargs: {"run": object()},
    )
    monkeypatch.setattr(detector_cli, "source_identity", lambda _source: "source")
    monkeypatch.setattr(
        detector_cli,
        "dataset_batches",
        lambda *_args, **_kwargs: iter(
            [
                (
                    "run",
                    [
                        {"problem_id": "already-complete", "run_idx": 0},
                        {"problem_id": "pending", "run_idx": 0},
                        {"problem_id": "beyond-limit", "run_idx": 0},
                    ],
                )
            ]
        ),
    )
    monkeypatch.setattr(detector_cli._DetectionWork, "process", process)

    destination = tmp_path / "observations.jsonl"
    args = SimpleNamespace(limit=1, workers=1, shard_count=1, shard_index=0)
    cohort = SimpleNamespace(sources=[{"run_id": "run"}])

    assert (
        detector_cli._run_detection(
            args,
            cohort,
            [{}],
            object(),
            [detector],
            destination,
            [],
        )
        == 0
    )
    assert visited == ["already-complete", "pending"]
    assert [row["source"]["task_id"] for row in read_detections(destination)] == [
        "pending"
    ]


def test_resume_requires_matching_evidence_rubric_taxonomy_and_judge() -> None:
    detector = _detector("ONE", _Provider({"ONE": "observed"}))
    analysis = detector.detect(_incident()).to_dict()
    record = detection_record(
        status="ok",
        analysis=analysis,
        rollout_id="run:task:0",
        run_id="run",
        task_id="task",
        repeat=0,
        lane="",
        benchmark="bench",
        model="model",
        agent_ref="agent",
        reward=1.0,
        judge=detector.judge(),
        digest_budget=None,
        window_budget=None,
        evidence_receipt=None,
        detection_latency_ms=1,
        selection={},
        judge_attempted=True,
    )
    prepared = {
        "status": "prepared",
        "rollout_id": "run:task:0",
        "incident": _incident(),
    }
    identity = detector_cli._detection_identity(prepared, detector)

    assert identity in completed_detection_identities([record])
    record["incident_sha256"] = "different"
    assert identity not in completed_detection_identities([record])

    later_incompatible_error = {**record, "status": "error"}
    record["incident_sha256"] = analysis["incident_sha256"]
    assert identity in completed_detection_identities([record, later_incompatible_error])
    same_identity_error = {**record, "status": "error"}
    assert identity not in completed_detection_identities([record, same_identity_error])


def test_resume_identity_includes_judge_visible_windows_and_artifact_source() -> None:
    detector = _detector("ONE", _Provider({"ONE": "not_observed"}))
    prepared = {
        "status": "prepared",
        "rollout_id": "run:task:0",
        "incident": _incident(),
        "windows": _windows(),
        "artifact_source": {"trace": {"steps": []}},
    }

    baseline = detector_cli._detection_identity(prepared, detector)
    changed_windows = copy.deepcopy(prepared)
    changed_windows["windows"][0]["ordered_trace"][0]["parts"][0]["text"] = "changed"
    changed_artifacts = copy.deepcopy(prepared)
    changed_artifacts["artifact_source"]["trace"]["steps"] = [
        {"event_ref": {"event_idx": 0}, "text": "changed"}
    ]

    assert detector_cli._detection_identity(changed_windows, detector) != baseline
    assert detector_cli._detection_identity(changed_artifacts, detector) != baseline


def test_resume_identity_defers_unwindowable_evidence_to_per_record_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = _detector("ONE", _Provider({"ONE": "not_observed"}))

    def fail_view(*_args: Any, **_kwargs: Any) -> Any:
        raise TraceWindowingError("atomic event cannot fit")

    monkeypatch.setattr(detector_cli, "detector_evidence_view", fail_view)

    assert detector_cli._detection_identity(
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "incident": _incident(),
        },
        detector,
    ) is None


def test_trace_only_evidence_view_uses_compacted_incident_after_windowing_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = _detector("ONE", _Provider({"ONE": "not_observed"}))
    original = _incident("uncompacted")
    fallback = _incident("compacted")
    seen: list[dict[str, Any]] = []

    def project(incident: dict[str, Any], *_args: Any, **_kwargs: Any) -> Any:
        seen.append(incident)
        if incident is original:
            raise TraceWindowingError("atomic unit is too large")
        return DetectorEvidenceView(incident, [], None)

    monkeypatch.setattr(detector_pipeline, "project_detector_evidence", project)

    prepared = {
        "status": "prepared",
        "rollout_id": "run:task:0",
        "trace_only_incident_source": original,
        "incident": fallback,
        "windows": [],
    }
    view = detector_pipeline.detector_evidence_view(detector, prepared)

    assert view.incident is fallback
    assert seen == [original, fallback]

    seen.clear()
    row = detector_pipeline.detect_prepared(detector, prepared)

    assert row["status"] == "ok"
    assert seen == [original, fallback]


def test_trace_only_detect_prepared_recovers_needs_windowing_from_verifier_artifact() -> None:
    from autofa.taxonomy.pipeline import prepare_rollout

    class _VerifierSource:
        def artifacts(self, _task_id: str, _repeat: int) -> list[dict[str, Any]]:
            return [{"name": "x" * 12_000, "role": "verifier", "text": "y" * 12_000}]

    item = {
        "problem_id": "task",
        "run_idx": 0,
        "lane": "",
        "benchmark": "bench",
        "model_id": "model",
        "agent_ref": "agent",
        "reward": 0.0,
        "response_text": json.dumps(
            {
                "execution": {
                    "rollout": {"task_id": "task", "repeat": 0, "n_events": 1},
                    "events": [
                        {
                            "event_idx": 0,
                            "lane": "",
                            "role": "user",
                            "parts": [{"part_idx": 0, "text": "short task"}],
                        }
                    ],
                    "tool_calls": [],
                    "availability": {
                        "events": {"status": "available"},
                        "tool_calls": {"status": "available"},
                    },
                }
            }
        ),
    }
    prepared = prepare_rollout(
        item,
        _VerifierSource(),
        run_id="run",
        max_serialized_characters=4_000,
        retain_trace_only_source=True,
    )
    assert prepared["status"] == "needs_windowing"
    assert isinstance(prepared.get("trace_only_incident_source"), dict)

    trace_only_detector = _detector("ONE", _Provider({"ONE": "not_observed"}))
    row = detector_pipeline.detect_prepared(trace_only_detector, prepared)

    assert row["status"] == "ok"
    assert row["analysis"]["verdict"] == "not_observed"
    assert detector_cli._detection_identity(prepared, trace_only_detector) is not None

    with_outcome_rubric = DetectorRubric(
        rubric_id="one-with-outcome",
        version="v0",
        body="Judge with outcome.",
        evidence_scope="with_outcome",
    )
    with_outcome_detector = Detector(
        None,
        _Provider({"one-with-outcome": "not_observed"}),
        with_outcome_rubric,
    )
    blocked = detector_pipeline.detect_prepared(with_outcome_detector, prepared)

    assert blocked["status"] == "needs_windowing"
    assert detector_cli._detection_identity(prepared, with_outcome_detector) is None


def test_trace_only_detect_prepared_keeps_needs_windowing_when_trace_cannot_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = _detector("ONE", _Provider({"ONE": "not_observed"}))

    def fail_project(*_args: Any, **_kwargs: Any) -> Any:
        raise TraceWindowingError("trace unit exceeds window budget")

    monkeypatch.setattr(detector_pipeline, "project_detector_evidence", fail_project)

    prepared = {
        "status": "needs_windowing",
        "rollout_id": "run:task:0",
        "trace_only_incident_source": _incident(),
        "max_serialized_characters": 4_000,
        "error_type": "TraceWindowingError",
        "error": "digest cannot fit",
    }
    row = detector_pipeline.detect_prepared(detector, prepared)

    assert row["status"] == "needs_windowing"
    assert row["error_type"] == "TraceWindowingError"
    assert "trace unit exceeds window budget" in row["error"]
    assert detector_cli._detection_identity(prepared, detector) is None


def _budget(target: int, *, windowed: bool) -> dict[str, Any]:
    return {"target_serialized_characters": target, "requires_windowing": windowed}


def test_trace_only_resume_ignores_outcome_only_digest_windowing() -> None:
    detector = _detector("ONE", _Provider({"ONE": "observed"}))
    record = detection_record(
        status="ok",
        analysis=detector.detect(_incident()).to_dict(),
        rollout_id="run:task:0",
        run_id="run",
        task_id="task",
        repeat=0,
        lane="",
        benchmark="bench",
        model="model",
        agent_ref="agent",
        reward=1.0,
        judge=detector.judge(),
        digest_budget=_budget(512_000, windowed=True),
        window_budget=None,
        evidence_receipt=None,
        detection_latency_ms=1,
        selection={},
        judge_attempted=True,
    )
    prepared = {"status": "prepared", "rollout_id": "run:task:0", "incident": _incident()}

    def identity(budget: dict[str, Any]) -> Any:
        return detector_cli._detection_identity({**prepared, "digest_budget": budget}, detector)

    assert identity(_budget(512_000, windowed=True)) in completed_detection_identities([record])
    assert identity(_budget(1_491_000, windowed=False)) in completed_detection_identities(
        [record]
    )
    record["window_budget"] = 512_000
    assert identity(_budget(512_000, windowed=True)) not in completed_detection_identities(
        [record]
    )


def test_non_default_window_budgets_use_their_own_evidence_cache(tmp_path: Path) -> None:
    default = detector_cli.DEFAULT_JUDGEMENT_CHARACTER_BUDGET

    assert detector_cli._evidence_cache_root(tmp_path, default) == tmp_path
    assert detector_cli._evidence_cache_root(tmp_path, 1_491_000) == tmp_path / "window-1491000"


def test_window_budget_option_defaults_to_judge_sizing() -> None:
    parser = detector_cli.build_detect_parser()

    assert parser.parse_args(["ONE", "--api-run", "run"]).max_characters is None
    assert parser.parse_args(
        ["ONE", "--api-run", "run", "--window-max-chars", "700000"]
    ).max_characters == 700_000


def test_detection_cohort_accepts_positive_and_zero_rewards() -> None:
    rows = [
        {
            "run_id": "run",
            "task_id": f"task-{reward}",
            "repeat": 0,
            "status": "ok",
            "ingest_status": "ok",
            "error": None,
            "is_scored": True,
            "reward": reward,
        }
        for reward in (0.0, 1.0)
    ]
    detector_cli._validate_cohort(SimpleNamespace(sources=[], rows=rows))


def test_detection_selects_all_matching_rollouts_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = detector_cli.build_detect_parser().parse_args(["ONE", "--api-run", "run"])
    args.sample_explicit = False
    captured: dict[str, Any] = {}
    selected = object()

    def select(**options: Any) -> object:
        captured.update(options)
        return selected

    monkeypatch.setattr(detector_cli, "select_cohort", select)

    result = detector_cli._select(args, detector_cli.build_detect_parser(), object())

    assert result is selected
    assert captured["per_run"] == 0
    assert captured["limit"] == 0
    assert captured["healthy_scored"] is True
    assert captured["failures"] is False
