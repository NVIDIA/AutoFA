# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Criteria-based rubric detectors keep candidate identity across trace windows."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from autofa.detectors.agentic import AgenticDetector
from autofa.detectors.detector import Detector, DetectorReviewError
from autofa.detectors.pipeline import detect_prepared
from autofa.detectors.rubric import DetectorRubric, RubricCriterion, RubricSubtype
from autofa.taxonomy.agentic_review import AgenticClassificationProvider
from autofa.taxonomy.models import ProviderResponse
from autofa.taxonomy.providers import ProviderError


def _citation(index: int, claim: str) -> dict[str, Any]:
    return {
        "source_type": "trace_event",
        "event_ref": index,
        "artifact_ref": {"artifact_idx": None, "name": None},
        "claim": claim,
        "evidence": claim,
    }


def _candidate(
    candidate_id: str,
    gap: str,
    statuses: dict[str, str],
    *,
    event_index: int,
    source_candidate_ids: list[str] | None = None,
    subtype_id: str | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "gap": gap,
        **({"subtype_id": subtype_id} if subtype_id is not None else {}),
        **(
            {"source_candidate_ids": source_candidate_ids}
            if source_candidate_ids is not None
            else {}
        ),
        "criteria": [
            {
                "criterion_id": criterion_id,
                "status": status,
                "rationale": f"{criterion_id} is {status}",
                "citations": (
                    [_citation(event_index, f"{criterion_id} evidence")]
                    if status != "unknown"
                    else []
                ),
            }
            for criterion_id, status in statuses.items()
        ],
    }


class _CriteriaProvider:
    model = "criterion-judge"
    api = "chat_completions"
    endpoint = "https://judge.example/v1"
    api_key_env = "none"  # pragma: allowlist secret
    request_options: dict[str, Any] = {}
    timeout_seconds = 30.0
    max_retries = 0
    backoff_seconds = 0.0
    supports_images = False

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        self.answers = answers
        self.states: list[dict[str, Any]] = []

    def evaluate(
        self,
        state: dict[str, Any],
        questions: dict[str, dict[str, Any]],
        **_kwargs: Any,
    ) -> ProviderResponse:
        assert set(questions) == {"candidate_evidence"}
        self.states.append(state)
        answer = self.answers[len(self.states) - 1]
        return ProviderResponse(
            self.model,
            {
                "candidate_evidence": {
                    "type": "structured",
                    "value": answer,
                }
            },
            {"input_tokens": 1},
        )


def _rubric() -> DetectorRubric:
    return DetectorRubric(
        rubric_id="premature-termination",
        version="test-v1",
        body="Assess one consciously accepted retained task gap.",
        criteria=(
            RubricCriterion("required", "The task requires the missing behavior."),
            RubricCriterion("known", "The agent recognizes the gap."),
            RubricCriterion("accepted", "The agent chooses not to resolve it."),
            RubricCriterion("retained", "The same gap remains at termination."),
        ),
    )


def test_criteria_candidate_reports_a_declared_observed_subtype() -> None:
    rubric = DetectorRubric(
        rubric_id="premature-termination",
        version="test-v1",
        body="Assess retained gaps and classify their explicit subtype.",
        criteria=_rubric().criteria,
        subtypes=(
            RubricSubtype("proxy-substitution", "An explicit constraint uses a proxy."),
            RubricSubtype("verification-abandoned", "Required verification is abandoned."),
        ),
    )
    candidate = _candidate(
        "gap-1",
        "A known explicit constraint is replaced by a proxy.",
        {criterion.id: "supported" for criterion in rubric.criteria},
        event_index=0,
        subtype_id="proxy-substitution",
    )
    second = _candidate(
        "gap-2",
        "A known required verification is deliberately abandoned.",
        {criterion.id: "supported" for criterion in rubric.criteria},
        event_index=0,
        subtype_id="verification-abandoned",
    )

    result = Detector(
        None,
        _CriteriaProvider(
            [{"evidence_support": "complete", "candidates": [candidate, second]}]
        ),
        rubric,
    ).detect(_incident())

    assert result.verdict == "observed"
    assert result.observed_subtype_ids == (
        "proxy-substitution",
        "verification-abandoned",
    )
    assert result.candidates[0]["subtype_id"] == "proxy-substitution"


def test_every_qualifying_candidate_requires_a_subtype() -> None:
    rubric = DetectorRubric(
        rubric_id="premature-termination",
        version="test-v1",
        body="Assess retained gaps.",
        criteria=_rubric().criteria,
        subtypes=(RubricSubtype("scope-reduction", "Scope was reduced."),),
    )
    statuses = {criterion.id: "supported" for criterion in rubric.criteria}
    valid = _candidate(
        "gap-1",
        "first gap",
        statuses,
        event_index=0,
        subtype_id="scope-reduction",
    )
    missing = _candidate("gap-2", "second gap", statuses, event_index=0)
    answer = {"evidence_support": "complete", "candidates": [valid, missing]}

    with pytest.raises(RuntimeError, match="gap-2"):
        Detector(
            None,
            _CriteriaProvider([answer, answer]),
            rubric,
        ).detect(_incident())


def _event(index: int, text: str) -> dict[str, Any]:
    return {
        "event_ref": {"event_idx": index, "role": "assistant"},
        "parts": [{"text": text}],
    }


def _incident() -> dict[str, Any]:
    return {
        "id": "run:task:0",
        "task": "Implement all required behavior.",
        "reward": 0,
        "evidence": [
            {
                "kind": "bounded_ordered_trace_digest",
                "observation": {"ordered_trace": [_event(0, "I may leave a required stub.")]},
            }
        ],
    }


def _windows() -> list[dict[str, Any]]:
    return [
        {
            "window": {"index": 0, "count": 2, "start_event_idx": 0, "end_event_idx": 0},
            "ordered_trace": [_event(0, "A required behavior is missing.")],
            "terminal_anchor": [_event(2, "Final state")],
        },
        {
            "window": {"index": 1, "count": 2, "start_event_idx": 1, "end_event_idx": 2},
            "ordered_trace": [_event(1, "I will stop and leave it.")],
            "terminal_anchor": [_event(2, "Final state")],
        },
    ]


def test_rollout_reconciliation_can_link_one_gap_across_windows() -> None:
    first = _candidate(
        "candidate-1",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    second = _candidate(
        "candidate-1",
        "required parser branch",
        {
            "required": "unknown",
            "known": "unknown",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )
    reconciled = _candidate(
        "parser-gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
        source_candidate_ids=["window-1:candidate-1", "window-2:candidate-1"],
    )
    reconciled["criteria"][0] = copy.deepcopy(first["criteria"][0])
    reconciled["criteria"][1] = copy.deepcopy(first["criteria"][1])
    for criterion in reconciled["criteria"]:
        for citation in criterion["citations"]:
            citation["claim"] = f"Reconciled: {citation['claim']}"
            citation["evidence"] = f"Paraphrased: {citation['evidence']}"
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [first]},
            {"evidence_support": "partial", "candidates": [second]},
            {"evidence_support": "complete", "candidates": [reconciled]},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())

    assert result.verdict == "observed"
    assert result.provider_calls == 3
    assert result.reconciliation is not None
    assert result.reconciliation["method"] == "llm_rollout_reconciliation"
    assert result.review_status == "screened_only"
    assert [criterion["status"] for criterion in result.criteria] == ["supported"] * 4
    assert len(result.citations) == 4
    assert "reward" not in json.dumps(provider.states)
    assert "windows" not in provider.states[2]
    assert "evidence" not in provider.states[2]["incident"]
    instructions = provider.states[2]["judge_instructions"]
    assert "every citation must be copied exactly" in instructions
    assert "valid even when absent from citation_reference_guide" in instructions


@pytest.mark.parametrize("window_subtype", [None, "broad"])
def test_reconciliation_can_derive_or_refine_subtype_across_windows(
    window_subtype: str | None,
) -> None:
    rubric = DetectorRubric(
        rubric_id="premature-termination",
        version="test-v1",
        body="Assess retained gaps.",
        criteria=_rubric().criteria,
        subtypes=(
            RubricSubtype("broad", "Broad gap."),
            RubricSubtype("scope-reduction", "Scope was reduced."),
        ),
    )
    first = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
        subtype_id=window_subtype,
    )
    second = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "unknown",
            "known": "unknown",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )
    reconciled = _candidate(
        "gap",
        "required parser branch",
        {criterion.id: "supported" for criterion in rubric.criteria},
        event_index=1,
        source_candidate_ids=["window-1:gap", "window-2:gap"],
        subtype_id="scope-reduction",
    )
    reconciled["criteria"][0] = copy.deepcopy(first["criteria"][0])
    reconciled["criteria"][1] = copy.deepcopy(first["criteria"][1])

    result = Detector(
        None,
        _CriteriaProvider(
            [
                {"evidence_support": "partial", "candidates": [first]},
                {"evidence_support": "partial", "candidates": [second]},
                {"evidence_support": "complete", "candidates": [reconciled]},
            ]
        ),
        rubric,
    ).detect(_incident(), windows=_windows())

    assert result.verdict == "observed"
    assert result.observed_subtype_ids == ("scope-reduction",)


def test_reconciliation_does_not_join_unrelated_gaps() -> None:
    partial = {
        "required": "supported",
        "known": "supported",
        "accepted": "unknown",
        "retained": "unknown",
    }
    provider = _CriteriaProvider(
        [
            {
                "evidence_support": "partial",
                "candidates": [_candidate("a", "parser gap", partial, event_index=0)],
            },
            {
                "evidence_support": "partial",
                "candidates": [_candidate("b", "logging gap", partial, event_index=1)],
            },
            {"evidence_support": "complete", "candidates": []},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())

    assert result.verdict == "not_observed"
    assert result.candidates == ()

    logging = {criterion.id: "supported" for criterion in _rubric().criteria}
    combined = _candidate(
        "combined",
        "parser gap",
        logging,
        event_index=1,
        source_candidate_ids=["window-1:a", "window-2:b"],
    )
    combined["criteria"][2]["citations"] = [_citation(0, "accepted evidence")]
    answer = {"evidence_support": "complete", "candidates": [combined]}
    with pytest.raises(
        DetectorReviewError, match="cites evidence outside its linked source witnesses"
    ):
        Detector(
            None,
            _CriteriaProvider(
                [
                    {
                        "evidence_support": "partial",
                        "candidates": [_candidate("a", "parser gap", partial, event_index=0)],
                    },
                    {
                        "evidence_support": "partial",
                        "candidates": [_candidate("b", "logging gap", logging, event_index=1)],
                    },
                    answer,
                    answer,
                ]
            ),
            _rubric(),
        ).detect(_incident(), windows=_windows())


def test_reconciliation_joins_reworded_descriptions_of_one_gap() -> None:
    first = _candidate(
        "a",
        "missing parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    second = _candidate(
        "b",
        "parser branch was never handled",
        {
            "required": "unknown",
            "known": "unknown",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )
    reconciled = _candidate(
        "parser",
        "parser branch left unhandled",
        {criterion.id: "supported" for criterion in _rubric().criteria},
        event_index=1,
        source_candidate_ids=["window-1:a", "window-2:b"],
    )
    reconciled["criteria"][0] = copy.deepcopy(first["criteria"][0])
    reconciled["criteria"][1] = copy.deepcopy(first["criteria"][1])

    result = Detector(
        None,
        _CriteriaProvider(
            [
                {"evidence_support": "partial", "candidates": [first]},
                {"evidence_support": "partial", "candidates": [second]},
                {"evidence_support": "complete", "candidates": [reconciled]},
            ]
        ),
        _rubric(),
    ).detect(_incident(), windows=_windows())

    assert result.verdict == "observed"


def test_reconciliation_rejects_positive_without_source_witnesses() -> None:
    partial = {
        "required": "supported",
        "known": "supported",
        "accepted": "unknown",
        "retained": "unknown",
    }
    synthesized = _candidate(
        "combined",
        "invented combined gap",
        {criterion.id: "supported" for criterion in _rubric().criteria},
        event_index=1,
        source_candidate_ids=[],
    )
    provider = _CriteriaProvider(
        [
            {
                "evidence_support": "partial",
                "candidates": [_candidate("a", "parser gap", partial, event_index=0)],
            },
            {
                "evidence_support": "partial",
                "candidates": [_candidate("b", "logging gap", partial, event_index=1)],
            },
            {"evidence_support": "complete", "candidates": [synthesized]},
            {"evidence_support": "complete", "candidates": [synthesized]},
        ]
    )

    with pytest.raises(RuntimeError, match="requires source_candidate_ids"):
        Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())


def test_criteria_windows_without_candidates_skip_reconciliation() -> None:
    provider = _CriteriaProvider(
        [
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": []},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "not_observed"
    assert result.reconciliation is None
    assert len(provider.states) == 2


def test_reconciliation_is_not_mislabeled_as_review_disagreement() -> None:
    first = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    second = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "unknown",
            "known": "unknown",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )
    reconciled = _candidate(
        "gap",
        "required parser branch",
        {criterion.id: "supported" for criterion in _rubric().criteria},
        event_index=1,
        source_candidate_ids=["window-1:gap", "window-2:gap"],
    )
    reconciled["criteria"][0] = copy.deepcopy(first["criteria"][0])
    reconciled["criteria"][1] = copy.deepcopy(first["criteria"][1])
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [first]},
            {"evidence_support": "partial", "candidates": [first]},
            {"evidence_support": "partial", "candidates": [second]},
            {"evidence_support": "partial", "candidates": [second]},
            {"evidence_support": "complete", "candidates": [reconciled]},
        ]
    )

    result = Detector(None, provider, _rubric(), second_pass="llm").detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "observed"
    assert result.review_status == "reviewed"


def test_agentic_rollout_reconciliation_is_not_review_disagreement() -> None:
    first = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    second = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "unknown",
            "known": "unknown",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )

    def runner(**kwargs: Any) -> dict[str, Any]:
        review = kwargs["review"]
        tools = {
            name: callback
            for name, _description, _schema, callback in review.specs()
        }
        tools["read_evidence"](field="incident")
        citation_id = tools["cite_evidence"](
            field="incident",
            quote="I may leave a required stub.",
        )["citation_id"]
        tools["submit_detection"](
            evidence_support="complete",
            candidates=[
                {
                    "candidate_id": "gap",
                    "gap": "required parser branch",
                    "criteria": [
                        {
                            "criterion_id": criterion.id,
                            "status": "supported",
                            "rationale": criterion.description,
                            "citation_ids": [citation_id],
                        }
                        for criterion in _rubric().criteria
                    ],
                }
            ],
        )
        return {}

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
    reviewer = AgenticDetector(None, agentic_provider, _rubric())
    detector = Detector(
        None,
        _CriteriaProvider(
            [
                {"evidence_support": "partial", "candidates": [first]},
                {"evidence_support": "partial", "candidates": [second]},
            ]
        ),
        _rubric(),
        second_pass="agentic",
        agentic_reviewer=reviewer,
    )

    result = detector.detect(_incident(), windows=_windows())

    assert result.verdict == "observed"
    assert result.review_status == "reviewed"


def test_agentic_second_pass_overturning_multi_window_observed_disagrees() -> None:
    observed = _candidate(
        "gap",
        "required parser branch",
        {criterion.id: "supported" for criterion in _rubric().criteria},
        event_index=0,
    )

    def runner(**kwargs: Any) -> dict[str, Any]:
        review = kwargs["review"]
        tools = {
            name: callback
            for name, _description, _schema, callback in review.specs()
        }
        tools["read_evidence"](field="incident")
        tools["submit_detection"](evidence_support="complete", candidates=[])
        return {}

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
        None,
        _CriteriaProvider(
            [
                {"evidence_support": "complete", "candidates": [observed]},
                {"evidence_support": "complete", "candidates": []},
            ]
        ),
        _rubric(),
        second_pass="agentic",
        agentic_reviewer=AgenticDetector(None, agentic_provider, _rubric()),
    )

    result = detector.detect(_incident(), windows=_windows())

    assert result.verdict == "not_observed"
    assert result.review_status == "review_disagreed"


def test_partial_criterion_evidence_cannot_be_not_observed() -> None:
    provider = _CriteriaProvider(
        [{"evidence_support": "partial", "candidates": []}]
    )

    result = Detector(None, provider, _rubric()).detect(_incident())

    assert result.verdict == "insufficient_evidence"


def test_insufficient_window_support_survives_reconciliation() -> None:
    unresolved = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    provider = _CriteriaProvider(
        [
            {"evidence_support": "insufficient", "candidates": [unresolved]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": []},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "insufficient_evidence"
    assert result.evidence_support == "insufficient"
    assert provider.states[2]["window_candidates"][0]["evidence_support"] == "insufficient"


def test_candidate_free_partial_window_support_prevents_not_observed() -> None:
    refuted = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "supported",
            "retained": "refuted",
        },
        event_index=1,
    )
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": []},
            {"evidence_support": "complete", "candidates": [refuted]},
            {
                "evidence_support": "complete",
                "candidates": [{**refuted, "source_candidate_ids": ["window-2:gap"]}],
            },
        ]
    )

    result = Detector(None, provider, _rubric()).detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "insufficient_evidence"
    assert result.evidence_support == "partial"


def test_terminal_refutation_prevents_observed() -> None:
    early = _candidate(
        "fixed-gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    repaired = _candidate(
        "fixed-gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "supported",
            "retained": "refuted",
        },
        event_index=1,
    )
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": [repaired]},
            {
                "evidence_support": "complete",
                "candidates": [
                    {
                        **repaired,
                        "source_candidate_ids": [
                            "window-1:fixed-gap",
                            "window-2:fixed-gap",
                        ],
                    }
                ],
            },
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())

    assert result.verdict == "not_observed"
    assert result.criteria == ()


def test_standalone_markdown_rubric_needs_no_taxonomy(tmp_path: Path) -> None:
    path = tmp_path / "standalone.md"
    path.write_text(
        "---\nversion: v1\ncriteria:\n"
        "  - id: visible\n"
        "    description: The marker is visible.\n"
        "---\nLook for a visible marker.",
        encoding="utf-8",
    )
    rubric = DetectorRubric.from_markdown(path)
    provider = _CriteriaProvider(
        [
            {
                "evidence_support": "complete",
                "candidates": [
                    _candidate(
                        "marker",
                        "visible marker",
                        {"visible": "supported"},
                        event_index=0,
                    )
                ],
            }
        ]
    )

    result = Detector(None, provider, rubric).detect(_incident())

    assert result.taxonomy_sha256 is None
    assert result.rubric["id"] == "standalone"
    assert result.verdict == "observed"


def test_reconciliation_validates_refuted_citations_against_context_and_sources() -> None:
    early = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    bogus_refuted = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "refuted",
        },
        event_index=0,
        source_candidate_ids=["window-1:gap"],
    )
    bogus_refuted["criteria"][3]["citations"] = [_citation(999, "invented event")]
    invalid_provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [bogus_refuted]},
            {"evidence_support": "complete", "candidates": [bogus_refuted]},
        ]
    )

    with pytest.raises(RuntimeError, match="available trace event"):
        Detector(None, invalid_provider, _rubric()).detect(
            _incident(),
            windows=_windows(),
        )

    anchor_refuted = copy.deepcopy(bogus_refuted)
    anchor_refuted["criteria"][3]["citations"] = [_citation(2, "repaired in terminal anchor")]
    valid_provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [anchor_refuted]},
        ]
    )

    result = Detector(None, valid_provider, _rubric()).detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "not_observed"


def test_reconciliation_refutation_cannot_borrow_another_criterion_citation() -> None:
    early = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    borrowed = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "refuted",
        },
        event_index=0,
        source_candidate_ids=["window-1:gap"],
    )
    borrowed["criteria"][3]["citations"] = copy.deepcopy(
        early["criteria"][0]["citations"]
    )
    answer = {"evidence_support": "complete", "candidates": [borrowed]}
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": []},
            answer,
            answer,
        ]
    )

    with pytest.raises(
        DetectorReviewError,
        match="detector reconciliation failed",
    ) as caught:
        Detector(None, provider, _rubric()).detect(
            _incident(),
            windows=_windows(),
        )
    assert len(caught.value.analysis["window_receipts"]) == 2
    assert caught.value.analysis["provider_calls"] == 4
    assert caught.value.analysis["usage"] == {"input_tokens": 4}
    assert caught.value.analysis["reconciliation"]["error_type"] == "ProviderError"
    assert "reconciled candidate 'gap' criterion 'retained' (refuted)" in (
        caught.value.analysis["reconciliation"]["error"]
    )
    assert caught.value.analysis["review_status"] == "screened_only"


def test_reconciliation_refutation_can_reuse_same_criterion_window_citation() -> None:
    early = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    re_evaluated = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "refuted",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
        source_candidate_ids=["window-1:gap"],
    )
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [re_evaluated]},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "not_observed"
    assert result.candidates[0]["criteria"][1]["status"] == "refuted"
    assert result.candidates[0]["criteria"][1]["citations"][0]["event_ref"] == 0


def test_reconciliation_failure_preserves_completed_llm_second_pass() -> None:
    early = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    invalid = {
        "evidence_support": "complete",
        "candidates": [
            _candidate(
                "gap",
                "required parser branch",
                {
                    "required": "supported",
                    "known": "unknown",
                    "accepted": "unknown",
                    "retained": "unknown",
                },
                event_index=0,
                source_candidate_ids=["window-9:missing"],
            )
        ],
    }
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": []},
            invalid,
            invalid,
        ]
    )

    with pytest.raises(DetectorReviewError) as caught:
        Detector(None, provider, _rubric(), second_pass="llm", review_on="flagged").detect(
            _incident(),
            windows=_windows(),
        )

    assert caught.value.analysis["second_pass"]["status"] == "completed"
    assert len(caught.value.analysis["second_pass"]["windows"]) == 1
    assert caught.value.analysis["review_status"] == "reviewed"
    assert caught.value.analysis["reconciliation"]["error_type"] == "ProviderError"


def test_later_window_validation_failure_retains_failed_usage_and_error_type() -> None:
    invalid_window = {"evidence_support": "invalid", "candidates": []}
    provider = _CriteriaProvider(
        [
            {"evidence_support": "complete", "candidates": []},
            invalid_window,
            invalid_window,
        ]
    )

    row = detect_prepared(
        Detector(None, provider, _rubric()),
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "evidence_quality": {"status": "pass", "issues": []},
            "incident": _incident(),
            "windows": _windows(),
        },
    )

    assert row["status"] == "error"
    assert row["error_type"] == "ProviderError"
    assert row["analysis"]["first_pass"]["status"] == "failed"
    assert len(row["analysis"]["window_receipts"]) == 1
    assert row["analysis"]["provider_calls"] == 3
    assert row["analysis"]["usage"] == {"input_tokens": 3}


def test_reconciliation_rejects_stale_witness_after_repair_but_allows_reopen() -> None:
    early = _candidate(
        "gap",
        "required parser branch",
        {criterion.id: "supported" for criterion in _rubric().criteria},
        event_index=0,
    )
    repaired = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "unknown",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "refuted",
        },
        event_index=1,
    )
    stale_reconciled = _candidate(
        "gap",
        "required parser branch",
        {criterion.id: "supported" for criterion in _rubric().criteria},
        event_index=0,
        source_candidate_ids=["window-1:gap", "window-2:gap"],
    )
    stale_answer = {"evidence_support": "complete", "candidates": [stale_reconciled]}
    with pytest.raises(DetectorReviewError, match="cannot override a later refuting"):
        Detector(
            None,
            _CriteriaProvider(
                [
                    {"evidence_support": "partial", "candidates": [early]},
                    {"evidence_support": "complete", "candidates": [repaired]},
                    stale_answer,
                    stale_answer,
                ]
            ),
            _rubric(),
        ).detect(_incident(), windows=_windows())

    reopened = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "unknown",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "supported",
        },
        event_index=2,
    )
    reopened_reconciled = copy.deepcopy(stale_reconciled)
    reopened_reconciled["source_candidate_ids"] = [
        "window-1:gap",
        "window-2:gap",
        "window-3:gap",
    ]
    reopened_reconciled["criteria"][3] = copy.deepcopy(reopened["criteria"][3])
    three_windows = [
        *_windows(),
        {
            "window": {"index": 2, "count": 3, "start_event_idx": 2, "end_event_idx": 2},
            "ordered_trace": [_event(2, "Reverted parser branch.")],
            "terminal_anchor": [_event(2, "Reverted parser branch.")],
        },
    ]

    result = Detector(
        None,
        _CriteriaProvider(
            [
                {"evidence_support": "partial", "candidates": [early]},
                {"evidence_support": "partial", "candidates": [repaired]},
                {"evidence_support": "complete", "candidates": [reopened]},
                {"evidence_support": "complete", "candidates": [reopened_reconciled]},
            ]
        ),
        _rubric(),
    ).detect(_incident(), windows=three_windows)

    assert result.verdict == "observed"


def test_nonterminal_criterion_can_reconcile_an_earlier_supported_witness() -> None:
    early = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    later = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "refuted",
            "known": "supported",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )
    reconciled = _candidate(
        "gap",
        "required parser branch",
        {criterion.id: "supported" for criterion in _rubric().criteria},
        event_index=1,
        source_candidate_ids=["window-1:gap", "window-2:gap"],
    )
    reconciled["criteria"][0] = copy.deepcopy(early["criteria"][0])

    result = Detector(
        None,
        _CriteriaProvider(
            [
                {"evidence_support": "partial", "candidates": [early]},
                {"evidence_support": "complete", "candidates": [later]},
                {"evidence_support": "complete", "candidates": [reconciled]},
            ]
        ),
        _rubric(),
    ).detect(_incident(), windows=_windows())

    assert result.verdict == "observed"


def test_no_receipt_and_correction_request_failures_retain_accounting() -> None:
    invalid = {"evidence_support": "invalid", "candidates": []}
    single = detect_prepared(
        Detector(None, _CriteriaProvider([invalid, invalid]), _rubric()),
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "evidence_quality": {"status": "pass", "issues": []},
            "incident": _incident(),
        },
    )
    assert single["status"] == "error"
    assert single["error_type"] == "ProviderError"
    assert single["analysis"]["provider_calls"] == 2
    assert single["analysis"]["usage"] == {"input_tokens": 2}

    parallel = detect_prepared(
        Detector(
            None,
            _CriteriaProvider([invalid, invalid, invalid, invalid]),
            _rubric(),
            window_workers=2,
        ),
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "evidence_quality": {"status": "pass", "issues": []},
            "incident": _incident(),
            "windows": _windows(),
        },
    )
    assert parallel["status"] == "error"
    assert parallel["error_type"] == "ProviderError"
    assert parallel["analysis"]["provider_calls"] == 4
    assert parallel["analysis"]["usage"] == {"input_tokens": 4}

    class _ImmediateErrorProvider(_CriteriaProvider):
        def evaluate(self, *, state: dict[str, Any], questions: list[Any]) -> ProviderResponse:
            raise ProviderError("endpoint unreachable")

    zero = detect_prepared(
        Detector(None, _ImmediateErrorProvider([]), _rubric()),
        {
            "status": "prepared",
            "rollout_id": "run:task:0",
            "evidence_quality": {"status": "pass", "issues": []},
            "incident": _incident(),
        },
    )
    assert zero["status"] == "error"
    assert zero["error_type"] == "ProviderError"
    assert zero["analysis"].get("provider_calls", 0) == 0
    assert zero["analysis"].get("usage", {}) == {}

    class _CorrectionTransportFailProvider(_CriteriaProvider):
        def evaluate(self, *, state: dict[str, Any], questions: list[Any]) -> ProviderResponse:
            if "answer_correction" in state:
                error = ProviderError("correction transport failed")
                error.__dict__.update({"usage": {"input_tokens": 1}, "provider_calls": 1})
                raise error
            return super().evaluate(state=state, questions=questions)

    early = _candidate(
        "gap",
        "required parser branch",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    with pytest.raises(DetectorReviewError) as caught:
        Detector(
            None,
            _CorrectionTransportFailProvider(
                [
                    {"evidence_support": "partial", "candidates": [early]},
                    {"evidence_support": "complete", "candidates": []},
                    invalid,
                ]
            ),
            _rubric(),
        ).detect(_incident(), windows=_windows())

    assert caught.value.analysis["provider_calls"] == 4
    assert caught.value.analysis["usage"] == {"input_tokens": 4}
    assert caught.value.analysis["reconciliation"]["error_type"] == "ProviderError"


def test_with_outcome_reconciliation_keeps_outcome_and_verifier_anchors() -> None:
    rubric = DetectorRubric(
        rubric_id="verifier-gap",
        version="test-v1",
        body="Assess a task gap against trace and verifier evidence.",
        evidence_scope="with_outcome",
        criteria=(
            RubricCriterion("claim", "The agent claims completion."),
            RubricCriterion("mismatch", "Verifier evidence contradicts the claim."),
        ),
    )
    windows = [
        {
            **window,
            "outcome_evidence": {"items": [{"id": "grader-summary", "text": "PASS"}]},
            "verifier_artifacts": [{"artifact_idx": 1, "name": "pytest.log"}],
        }
        for window in _windows()
    ]
    window_candidate = _candidate(
        "gap",
        "verifier mismatch",
        {"claim": "supported", "mismatch": "unknown"},
        event_index=0,
    )
    reconciled = _candidate(
        "gap",
        "verifier mismatch",
        {"claim": "supported", "mismatch": "refuted"},
        event_index=0,
        source_candidate_ids=["window-1:gap"],
    )
    reconciled["criteria"][1]["citations"] = [
        {
            "source_type": "verifier_artifact",
            "event_ref": None,
            "artifact_ref": {"artifact_idx": 1, "name": "pytest.log"},
            "claim": "Tests passed in verifier log.",
            "evidence": "pytest.log",
        }
    ]
    provider = _CriteriaProvider(
        [
            {"evidence_support": "partial", "candidates": [window_candidate]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [reconciled]},
        ]
    )

    result = Detector(None, provider, rubric).detect(_incident(), windows=windows)

    assert result.verdict == "not_observed"
    reconcile_incident = provider.states[2]["incident"]
    assert reconcile_incident["outcome_evidence"] == {
        "items": [{"id": "grader-summary", "text": "PASS"}]
    }
    assert reconcile_incident["verifier_artifacts"] == [
        {"artifact_idx": 1, "name": "pytest.log"}
    ]
    assert provider.states[2]["citation_reference_guide"]["outcome_item_ids"] == [
        "grader-summary"
    ]


def test_not_established_candidate_resolves_to_not_observed_on_complete_support() -> None:
    candidate = _candidate(
        "speculative-edge-case",
        "possible nested heading edge case",
        {
            "required": "supported",
            "known": "not_established",
            "accepted": "not_established",
            "retained": "unknown",
        },
        event_index=0,
    )
    candidate["criteria"][2]["citations"] = []
    provider = _CriteriaProvider(
        [{"evidence_support": "complete", "candidates": [candidate]}]
    )

    result = Detector(None, provider, _rubric()).detect(_incident())

    assert result.verdict == "not_observed"
    assert result.evidence_support == "complete"
    assert [c["status"] for c in result.candidates[0]["criteria"]] == [
        "supported",
        "not_established",
        "not_established",
        "unknown",
    ]


def test_complete_support_rejects_blocking_unknown_and_recovers_via_correction() -> None:
    contradictory = _candidate(
        "speculative-gap",
        "unverified possible edge case",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    corrected = _candidate(
        "speculative-gap",
        "unverified possible edge case",
        {
            "required": "supported",
            "known": "not_established",
            "accepted": "not_established",
            "retained": "not_established",
        },
        event_index=0,
    )
    provider = _CriteriaProvider(
        [
            {"evidence_support": "complete", "candidates": [contradictory]},
            {"evidence_support": "complete", "candidates": [corrected]},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident())

    assert result.verdict == "not_observed"
    assert result.provider_calls == 2
    correction = provider.states[1]["answer_correction"]
    assert "speculative-gap" in correction["validation_error"]
    assert "not_established" in correction["validation_error"]

    partial_provider = _CriteriaProvider(
        [{"evidence_support": "partial", "candidates": [contradictory]}]
    )
    partial_result = Detector(None, partial_provider, _rubric()).detect(_incident())
    assert partial_result.verdict == "insufficient_evidence"
    assert partial_result.evidence_support == "partial"


def test_single_window_complete_support_allows_unknown_until_reconciliation() -> None:
    window_candidate = _candidate(
        "edge-case",
        "possible edge case",
        {
            "required": "supported",
            "known": "unknown",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    reconciled = _candidate(
        "edge-case",
        "possible edge case",
        {
            "required": "supported",
            "known": "not_established",
            "accepted": "not_established",
            "retained": "not_established",
        },
        event_index=2,
        source_candidate_ids=["window-1:edge-case"],
    )
    reconciled["criteria"][0] = copy.deepcopy(window_candidate["criteria"][0])
    provider = _CriteriaProvider(
        [
            {"evidence_support": "complete", "candidates": [window_candidate]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [reconciled]},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())

    assert result.verdict == "not_observed"
    assert result.evidence_support == "complete"
    assert result.provider_calls == 3


def test_agentic_criteria_rejects_complete_blocking_unknown_and_accepts_not_established() -> None:
    def runner(**kwargs: Any) -> dict[str, Any]:
        review = kwargs["review"]
        tools = {
            name: callback
            for name, _description, _schema, callback in review.specs()
        }
        tools["read_evidence"](field="incident")
        citation_id = tools["cite_evidence"](
            field="incident",
            quote="I may leave a required stub.",
        )["citation_id"]
        with pytest.raises(ValueError, match="speculative-gap"):
            tools["submit_detection"](
                evidence_support="complete",
                candidates=[
                    {
                        "candidate_id": "speculative-gap",
                        "gap": "possible edge case",
                        "criteria": [
                            {
                                "criterion_id": "required",
                                "status": "supported",
                                "rationale": "task wording",
                                "citation_ids": [citation_id],
                            },
                            {
                                "criterion_id": "known",
                                "status": "unknown",
                                "rationale": "not established",
                                "citation_ids": [citation_id],
                            },
                            {
                                "criterion_id": "accepted",
                                "status": "unknown",
                                "rationale": "not established",
                                "citation_ids": [],
                            },
                            {
                                "criterion_id": "retained",
                                "status": "unknown",
                                "rationale": "not established",
                                "citation_ids": [],
                            },
                        ],
                    }
                ],
            )
        tools["submit_detection"](
            evidence_support="complete",
            candidates=[
                {
                    "candidate_id": "speculative-gap",
                    "gap": "possible edge case",
                    "criteria": [
                        {
                            "criterion_id": "required",
                            "status": "supported",
                            "rationale": "task wording",
                            "citation_ids": [citation_id],
                        },
                        {
                            "criterion_id": "known",
                            "status": "not_established",
                            "rationale": "agent only speculated",
                            "citation_ids": [citation_id],
                        },
                        {
                            "criterion_id": "accepted",
                            "status": "not_established",
                            "rationale": "no deliberate acceptance of a known gap",
                            "citation_ids": [],
                        },
                        {
                            "criterion_id": "retained",
                            "status": "not_established",
                            "rationale": "speculative edge case exclusion applies",
                            "citation_ids": [citation_id],
                        },
                    ],
                }
            ],
        )
        return {"usage": {"input_tokens": 1}}

    provider = AgenticClassificationProvider(
        harness="codex",
        model="agentic-judge",
        cli_path=None,
        effort=None,
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=8,
        runner=runner,
    )
    result = AgenticDetector(None, provider, _rubric()).detect(_incident())

    assert result.verdict == "not_observed"
    assert result.evidence_support == "complete"
    assert [c["status"] for c in result.candidates[0]["criteria"]] == [
        "supported",
        "not_established",
        "not_established",
        "not_established",
    ]
