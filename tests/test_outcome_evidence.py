# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Outcome rules and evaluator evidence stay separate from candidate traces."""

from __future__ import annotations

import json
from typing import Any

import pytest

from autofa.data.gym_adapter import _outcome
from autofa.data.outcomes import (
    discovery_is_correct,
    efficiency_outcome,
    is_discovery_success,
    is_failure_reward,
    is_healthy_scored,
    is_scored_failure,
    population_outcome,
)
from autofa.data.remote_api import DataApiClient
from autofa.data.row_index import _row_is_correct
from autofa.data.source_errors import SourceDataError
from autofa.taxonomy.outcome_evidence import (
    MAX_OUTCOME_EVIDENCE_CHARACTERS,
    load_outcome_evidence_record,
    project_outcome_evidence,
)

HEALTHY = {"status": "ok", "ingest_status": "ok", "error": None, "is_scored": True}


def _output(text: str) -> dict[str, Any]:
    return {"output": [{"content": [{"text": text}]}]}


def _items(evidence: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    return [item for item in evidence["items"] if item["id"].startswith(prefix)]


# --- Workflow outcome rules ---

def test_workflow_outcome_rules_remain_explicit() -> None:
    row = {**HEALTHY, "reward": 0.5, "accuracy": 0.5}
    assert not is_failure_reward(row["reward"])
    assert is_healthy_scored(row)
    assert not is_scored_failure(row)
    assert discovery_is_correct(row)
    assert is_discovery_success(row)
    assert efficiency_outcome(row["reward"]) == "fail"
    assert population_outcome(row["reward"]) == "pass"
    # Without an accuracy field, discovery correctness falls back to the canonical reward.
    assert not is_discovery_success({**HEALTHY, "reward": 0.49})
    assert is_discovery_success({**HEALTHY, "reward": 0.5})


def test_string_outcome_labels_follow_the_gym_rule() -> None:
    # Text labels parse like gym_adapter._outcome: true/false/1/0 matched
    # case-insensitively, anything else rejected. bool("false") is True, so
    # the plain conversion read every failed outcome as a success.
    for text, expected in (
        ("true", True), ("false", False), ("1", True), ("0", False),
        ("True", True), ("FALSE", False),
    ):
        assert discovery_is_correct({"is_correct": text}) is expected
        assert _row_is_correct({"is_correct": text}) is expected
    for bad in ("yes", "resolved", "0.7", " true"):
        with pytest.raises(ValueError):
            discovery_is_correct({"is_correct": bad})
        with pytest.raises(ValueError):
            _row_is_correct({"is_correct": bad})


def test_blank_is_correct_falls_back_to_aliases_then_accuracy() -> None:
    # A blank label counts as missing, as on main, so resolved and the
    # other aliases still apply; only a non-blank unknown label raises.
    for blank in ("", "   ", b""):
        assert discovery_is_correct({"is_correct": blank, "resolved": True}) is True
        assert _row_is_correct({"is_correct": blank, "resolved": True}) is True
        assert discovery_is_correct({"is_correct": blank, "correct": "false"}) is False
        # No alias value: blank reads as False, as on main, and does not
        # fall through to accuracy.
        assert _row_is_correct({"is_correct": blank, "accuracy": "0.7"}) is False
        assert discovery_is_correct({"is_correct": blank, "accuracy": 0.7}) is False
        assert _row_is_correct({"is_correct": blank}) is False
    assert _row_is_correct({"is_correct": "", "resolved": "", "accuracy": 1}) is False
    assert discovery_is_correct({"is_correct": "", "accuracy": "", "reward": 1}) is False
    assert _row_is_correct({"accuracy": ""}) is False
    assert discovery_is_correct({"accuracy": "", "reward": 1}) is False


def test_string_accuracy_fallback_reads_labels_not_truthiness() -> None:
    assert discovery_is_correct({"accuracy": "false"}) is False
    assert _row_is_correct({"accuracy": "false"}) is False
    assert discovery_is_correct({"accuracy": "true"}) is True
    assert _row_is_correct({"accuracy": "true"}) is True
    # Numeric strings still take the numeric threshold path.
    assert discovery_is_correct({"accuracy": "0.7"}) is True
    assert discovery_is_correct({"accuracy": "0.2"}) is False
    assert _row_is_correct({"accuracy": "0.7"}) is True
    assert _row_is_correct({"accuracy": "0.2"}) is False
    with pytest.raises(ValueError):
        discovery_is_correct({"accuracy": "unscored"})
    with pytest.raises(ValueError):
        _row_is_correct({"accuracy": "unscored"})


def test_bytes_outcome_labels_decode_as_text() -> None:
    # A Parquet binary column comes back as bytes, and bool(b"false") is
    # True, so binary labels decode as UTF-8 and parse like their text form.
    for raw, expected in (
        (b"true", True), (b"false", False), (b"1", True), (b"0", False),
        (b"FALSE", False),
    ):
        assert discovery_is_correct({"is_correct": raw}) is expected
        assert _row_is_correct({"is_correct": raw}) is expected
    for bad in (b"yes", b"\xff\xfe"):
        with pytest.raises(ValueError):
            discovery_is_correct({"is_correct": bad})
        with pytest.raises(ValueError):
            _row_is_correct({"is_correct": bad})


def test_boolean_and_numeric_labels_are_unchanged() -> None:
    assert discovery_is_correct({"is_correct": True}) is True
    assert discovery_is_correct({"is_correct": False}) is False
    assert discovery_is_correct({"is_correct": 1}) is True
    assert discovery_is_correct({"is_correct": 0}) is False
    assert _row_is_correct({"is_correct": 0.0}) is False
    # Missing labels: discovery falls back to the reward, the index says None.
    assert _row_is_correct({}) is None
    assert _row_is_correct({"is_correct": None}) is None
    assert discovery_is_correct({"reward": 0.5}) is True


def test_gym_outcome_uses_the_shared_string_mapping() -> None:
    assert _outcome({"is_correct": "FALSE"}) == (False, 0.0)
    assert _outcome({"resolved": "1"}) == (True, 1.0)
    with pytest.raises(ValueError):
        _outcome({"is_correct": "yes"})


def test_invalid_rewards_are_unscored() -> None:
    for value in (None, True, "bad", float("nan")):
        assert efficiency_outcome(value) == "unscored"
        assert population_outcome(value) == "unscored"
        assert not is_failure_reward(value)
        row = {**HEALTHY, "reward": value}
        assert not is_healthy_scored(row)
        assert not is_discovery_success(row)


# --- Evaluator outcome evidence projection ---

def test_comparison_trials_are_oriented_to_the_candidate() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0,
        "rubric_pretty": "Prefer clinically safe and complete work.",
        "judge_response": {"per_ref_repeat": [{
            "ref_id": "reference", "trial_judges": ["j1", "j2", "j3"],
            "raw_responses": ["Reference is safer. BOXED[A]",
                              "The candidate is more complete. BOXED[A]",
                              "They are equivalent. BOXED[TIE]"],
        }]},
        "baseline_answer": "Reference response",
        "policy_answer": "Candidate response",
        "games": [
            {"verdict": "[[BB]]",
             "response": _output("Both answers contain language errors. [[BB]]")},
            {"verdict": "[[A>>B]]", "response": _output("The reference is better. [[A>>B]]")},
        ],
    }, source_ref="artifacts/evaluator_rollouts.jsonl:10")
    trials = _items(evidence, "comparison")
    assert evidence["semantics"] == "comparative"
    assert [item["value"]["candidate_label"] for item in trials] == ["B", "A", "B"]
    assert [item["value"]["candidate_outcome"] for item in trials] == ["loss", "win", "tie"]
    games = _items(evidence, "pairwise-game")
    assert [item["value"]["candidate_label"] for item in games] == ["A", "B"]
    assert [item["value"]["candidate_outcome"] for item in games] == ["both_bad", "loss"]
    # The judge's rationale is parsed out of the Responses-style game output.
    assert "language errors" in games[0]["text"]
    assert receipt["status"] == "included"
    assert receipt["items_omitted"] == 0


def test_pairwise_judge_prompt_is_typed_as_evaluator_rubric() -> None:
    system = {"role": "system",
              "content": "Compare both answers for correctness and helpfulness."}
    user = {"role": "user",
            "content": "Candidate and reference answers belong to the evaluator."}
    evidence, _receipt = project_outcome_evidence({
        "baseline_answer": "Reference",
        "policy_answer": "Candidate",
        "games": [
            {"responses_create_params": {"input": [system, user]}, "verdict": "[[B>>A]]",
             "response": _output("B is more accurate. [[B>>A]]")},
            {"responses_create_params": {"input": [system]}, "verdict": "[[A>>B]]",
             "response": _output("A is more accurate. [[A>>B]]")},
        ],
    }, source_ref="raw.jsonl:30")

    rubrics = [item for item in evidence["items"] if item["kind"] == "evaluator_rubric"]
    assert len(rubrics) == 1
    assert rubrics[0]["subject"] == "evaluator"
    assert rubrics[0]["source_path"] == "games[0].responses_create_params.input[0]"
    assert "correctness and helpfulness" in rubrics[0]["text"]
    assert "Candidate and reference answers belong" not in json.dumps(evidence)


def test_reference_and_metric_fields_are_projected_without_candidate_response() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0, "answer": "F", "candidates": ["A", "B", "C", "D", "E", "F"], "score": 0,
        "response": {"output": "candidate response stays in the trace",
                     "incomplete_details": {"reason": "max_output_tokens"}},
        "benchmark/component": 0.1,
    }, source_ref="raw.jsonl:20")
    assert evidence["semantics"] == "reference"
    assert {item["source_path"] for item in evidence["items"]} >= {
        "answer", "candidates", "benchmark/component", "response",
    }
    assert "candidate response stays in the trace" not in json.dumps(evidence)
    assert "response" in receipt["fields_found"]

    unknown, unknown_receipt = project_outcome_evidence({
        "answer": "candidate-owned field",
        "games": [{"verdict": "[[A>>B]]"}, {"verdict": "[[B>>A]]"}],
    }, source_ref="unknown.jsonl:1")
    assert unknown["semantics"] == "unknown"
    assert unknown["items"] == []
    assert "answer" not in unknown_receipt["fields_found"]
    assert "games" not in unknown_receipt["fields_found"]

    beside_response, _ = project_outcome_evidence(
        {"answer": "38", "response": {"status": "completed"}, "reward": 0.0},
        source_ref="reference.jsonl:1",
    )
    assert beside_response["semantics"] == "reference"
    assert next(
        item["value"] for item in beside_response["items"] if item["source_path"] == "answer"
    ) == "38"

    metric, _ = project_outcome_evidence(
        {"reward": 0.0, "step_results": [True, False], "num_steps_passed": 1},
        source_ref="scicode.jsonl:1",
    )
    assert metric["semantics"] == "metric"
    assert metric["observed_outcome"]["step_results"] == [True, False]


def test_tau2_reward_info_projects_action_and_database_failures() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0,
        "result": {"reward_info": {
            "reward": 0.0, "reward_basis": ["DB"], "reward_breakdown": {"DB": 0.0},
            "db_check": {"db_match": False, "db_reward": 0.0},
            "action_checks": [{
                "action": {"action_id": "002_0", "requestor": "user",
                           "name": "apply_for_credit_card",
                           "arguments": {"card_type": "Platinum Rewards Card"}},
                "action_match": False, "action_reward": 0.0, "tool_type": "write",
            }],
        }},
    }, source_ref="artifacts/evaluator_rollouts.jsonl:42")

    assert evidence["semantics"] == "judge"
    by_id = {item["id"]: item for item in evidence["items"]}
    assert by_id["tau2-reward-summary"]["value"]["db_check"]["db_match"] is False
    action = by_id["tau2-action-check-0"]["value"]
    assert action["action"]["name"] == "apply_for_credit_card"
    assert action["action_match"] is False
    assert "result.reward_info" in receipt["fields_found"]


def test_execution_outcome_projects_bounded_test_evidence() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0, "resolved": False, "evaluation_completed": True,
        "failure_kind": "tests_failed",
        # Failure lines in the middle of a long log survive the excerpt.
        "test_output": "\n".join(["setup" * 500, "test_widget FAILED",
                                  "AssertionError: expected 3", "teardown" * 500]),
        "test_results": {"passed": 2, "failed": 3},
        "golden_patch_output": "REFERENCE SOLUTION MUST NOT BE EXPOSED",
    }, source_ref="results/evaluator_rollouts.jsonl:42")

    assert evidence["semantics"] == "judge"
    assert evidence["observed_outcome"] == {"reward": 0.0}
    by_id = {item["id"]: item for item in evidence["items"]}
    assert by_id["execution-summary"]["value"]["failure_kind"] == "tests_failed"
    assert by_id["test-results"]["value"] == {"passed": 2, "failed": 3}
    assert "expected 3" in by_id["test-output"]["text"]
    assert by_id["test-output"]["value"]["failure_excerpt"] is True
    assert "REFERENCE SOLUTION" not in json.dumps(evidence)
    assert {"execution", "test_output", "test_results"} <= set(receipt["fields_found"])


def test_generic_evaluator_metadata_projects_output_mismatch() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0,
        "metadata": {
            "inputs": "large task input must not be copied",
            "output": "0 0 23 22", "expected": "22 23 0 0", "error_code": -2,
            "error_message": "Wrong answer at output_line_idx=0: 0 0 23 22 != 22 23 0 0",
        },
        "result": [True, True, True, True, -2],
    }, source_ref="results/evaluator_rollouts.jsonl:7")

    assert evidence["semantics"] == "judge"
    item = next(item for item in evidence["items"] if item["id"] == "evaluator-metadata")
    assert item["value"]["output"] == "0 0 23 22"
    assert item["value"]["expected"] == "22 23 0 0"
    assert item["value"]["error_code"] == -2
    assert item["value"]["result"][-1] == -2
    assert "inputs" not in item["value"]
    assert "metadata" in receipt["fields_found"]


def test_candidate_patch_is_bounded_without_exposing_golden_patch() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0,
        "model_patch": "diff --git a/a.py b/a.py\n" + ("+candidate change\n" * 300),
        "golden_patch": "SECRET REFERENCE PATCH",
        "reference_patch": "ANOTHER SECRET PATCH",
    }, source_ref="results/evaluator_rollouts.jsonl:9")

    item = next(item for item in evidence["items"] if item["id"] == "candidate-patch")
    assert item["kind"] == "candidate_patch"
    assert item["text"]["truncated"] is True
    assert item["value"]["full_characters"] > 1_200
    assert "SECRET REFERENCE" not in json.dumps(evidence)
    assert "model_patch" in receipt["fields_found"]


def test_four_comparison_rationales_fit_the_outcome_budget() -> None:
    evidence, receipt = project_outcome_evidence({
        "rubric_pretty": "rubric " * 600,
        "judge_response": {"per_ref_repeat": [{
            "ref_id": "reference", "trial_judges": ["j1", "j2", "j3", "j4"],
            "raw_responses": [("finding " * 400) + f"BOXED[{verdict}]"
                              for verdict in ("A", "B", "A", "B")],
        }]},
    }, source_ref="raw.jsonl:40")
    trials = _items(evidence, "comparison")
    assert len(trials) == 4
    assert all(item["text"]["truncated"] for item in trials)
    assert receipt["items_omitted"] == 0
    assert receipt["truncated"] is True
    assert (len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")))
            <= MAX_OUTCOME_EVIDENCE_CHARACTERS)


def test_comparison_trials_without_judge_names_are_projected() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0,
        "judge_response": {"per_ref_repeat": [{
            "ref_repeat": "task-example",
            "raw_responses": ["Reference A is better. BOXED[A]",
                              "Reference B is better. BOXED[B]"],
        }]},
    }, source_ref="artifacts/evaluator_rollouts.jsonl:99")
    trials = _items(evidence, "comparison")
    assert evidence["semantics"] == "comparative"
    assert [item["value"]["candidate_outcome"] for item in trials] == ["loss"] * 2
    assert {item["value"]["reference_id"] for item in trials} == {"task-example"}
    assert all(item["value"]["judge"] is None for item in trials)
    assert "judge_response" in receipt["fields_found"]


def test_evaluator_results_take_priority_over_large_references() -> None:
    evidence, receipt = project_outcome_evidence({
        "expected_answer": "reference " * 2_000,
        "choices": ["choice " * 1_000 for _ in range(4)],
        "rubric": "rubric " * 1_000,
        "test_results": {"failed": ["test_decisive"]},
        "test_output": "test_decisive FAILED\nAssertionError: expected 3, actual 4",
    }, source_ref="results.jsonl:1")

    item_ids = [item["id"] for item in evidence["items"]]
    assert "test-results" in item_ids
    assert "test-output" in item_ids
    assert item_ids.index("test-results") < item_ids.index("reference-expected_answer")
    assert receipt["truncated"] is True


def test_raw_record_fetch_uses_source_offset_and_is_optional(monkeypatch) -> None:
    client = DataApiClient("https://example.test")
    raw = json.dumps({"reward": 0, "expected_answer": "A"}) + "\n"
    calls: list[tuple[str, dict[str, Any] | None]] = []

    def fake_get_json(path: str, query: dict[str, Any] | None = None) -> Any:
        calls.append((path, query))
        return {"text": raw, "length": len(raw.encode()), "eof": True}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    evidence, receipt, _ = load_outcome_evidence_record(
        client, {"run_id": "run", "raw_record_ref": "records.jsonl:42"}, []
    )
    assert evidence["semantics"] == "reference"
    assert receipt["source_ref"] == "records.jsonl:42"
    assert calls[0][1]["offset"] == 42

    evidence, receipt, _ = load_outcome_evidence_record(
        client, {"run_id": "run"}, [{"name": "answer.pdf", "role": "output"}]
    )
    assert receipt["status"] == "absent"
    assert [item["id"] for item in evidence["items"]] == ["artifact-inventory"]


def test_unavailable_raw_record_uses_only_allowlisted_artifact_fallback() -> None:
    class MissingSource:
        def read_raw_record(self, run_id, source_ref):
            raise SourceDataError("source logs were removed")

    artifacts = [
        {
            "name": "tests.log",
            "kind": "log",
            "role": "verifier",
            "text": "FAILED test_decisive",
        },
        {
            "name": "model.patch",
            "kind": "patch",
            "role": "output",
            "text": "diff --git a/a.py b/a.py\n+candidate",
        },
        {
            "name": "other.patch",
            "kind": "patch",
            "role": "output",
            "text": "ARBITRARY OUTPUT PATCH",
        },
        {
            "name": "golden.patch",
            "kind": "patch",
            "role": "verifier",
            "text": "SECRET REFERENCE PATCH",
        },
    ]
    evidence, receipt, record = load_outcome_evidence_record(
        MissingSource(),
        {"run_id": "run", "raw_record_ref": "missing.jsonl:0"},
        artifacts,
    )

    assert record is None and receipt["status"] == "artifact_fallback"
    patch = next(item for item in evidence["items"] if item["id"] == "candidate-patch")
    assert patch["text"] == "diff --git a/a.py b/a.py\n+candidate"
    serialized = json.dumps(evidence)
    assert "ARBITRARY OUTPUT PATCH" not in serialized
    assert "SECRET REFERENCE PATCH" not in serialized


def test_hydrated_candidate_patch_is_bounded_with_the_full_size_recorded() -> None:
    class MissingSource:
        def read_raw_record(self, run_id, source_ref):
            raise SourceDataError("source logs were removed")

    text = "diff --git a/a.py b/a.py\n" + ("+candidate change\n" * 1_000)
    evidence, receipt, _record = load_outcome_evidence_record(
        MissingSource(),
        {"run_id": "run", "raw_record_ref": "missing.jsonl:0"},
        [{
            "name": "model.patch",
            "kind": "patch",
            "role": "output",
            "text": text,
        }],
    )

    patch = next(item for item in evidence["items"] if item["id"] == "candidate-patch")
    assert patch["text"]["truncated"] is True
    assert patch["text"]["characters"] == len(text)
    assert patch["value"]["full_characters"] == len(text)
    assert receipt["truncated"] is True
    assert len(json.dumps(evidence, ensure_ascii=False)) < MAX_OUTCOME_EVIDENCE_CHARACTERS


def test_hydrated_candidate_patch_complements_a_readable_raw_record() -> None:
    class Source:
        def read_raw_record(self, run_id, source_ref):
            return {"reward": 0, "test_output": "FAILED test_decisive"}

    evidence, receipt, record = load_outcome_evidence_record(
        Source(),
        {"run_id": "run", "raw_record_ref": "results.jsonl:0"},
        [{
            "name": "model.patch",
            "kind": "patch",
            "role": "output",
            "text": "diff --git a/a.py b/a.py\n+candidate",
        }],
    )

    assert record is not None and receipt["status"] == "included"
    patch = next(item for item in evidence["items"] if item["id"] == "candidate-patch")
    assert patch["text"].endswith("+candidate")
    assert patch["value"]["artifact_fallback"] is False


def test_structured_verdict_projects_unmet_goals_and_notes_without_reference_or_telemetry() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0,
        "judge_score": 0.22,
        "evaluation_completed": True,
        "n_simulator_messages": 3,
        "user_correction": 1.2,
        "intent_coverage": {"overall_score": 0.67, "coverage_rate": 0.67},
        "verdict": {
            "verdict": "incorrect",
            "judge_score": 0.22,
            "rubric_source": "canonical_goals.json",
            "test_reward_raw": 1.0,
            "test_reward_source": "judge_optional_tests",
            "judge_notes": "Missed relative delay support and broke claimOneTimeSchedule.",
            "judge_close": {"agent_observations": {"records": ["HUGE TELEMETRY"]}},
            "golden_patch": "SECRET GOLDEN PATCH",
            "goal_results": [
                {"id": "goal_0", "met": True, "evidence": "Substantive patch present."},
                {
                    "id": "goal_1",
                    "met": False,
                    "evidence": "claimOneTimeSchedule uses .get() on UPDATE.",
                },
                {"id": "goal_2", "met": False, "evidence": "No delayMs parameter implemented."},
            ],
        },
        "judge_outcome": {
            "status": "completed",
            "error": None,
            "terminal_text": "Score 0.22 (incorrect).",
        },
    }, source_ref="artifacts/rollouts.jsonl:0")

    assert evidence["semantics"] == "judge"
    assert evidence["observed_outcome"]["judge_score"] == 0.22
    by_id = {item["id"]: item for item in evidence["items"]}
    summary = by_id["structured-verdict-summary"]["value"]
    assert summary["verdict"] == "incorrect"
    assert summary["goals_met"] == 1
    assert summary["goals_total"] == 3
    assert summary["unmet_goal_ids"] == ["goal_1", "goal_2"]
    assert summary["test_reward_raw"] == 1.0
    assert summary["n_simulator_messages"] == 3
    assert "Missed relative delay" in by_id["structured-verdict-notes"]["text"]
    goal_order = [
        item["id"] for item in evidence["items"] if item["id"].startswith("verdict-goal-")
    ]
    assert goal_order[:2] == ["verdict-goal-goal_1", "verdict-goal-goal_2"]
    serialized = json.dumps(evidence)
    assert "HUGE TELEMETRY" not in serialized
    assert "SECRET GOLDEN PATCH" not in serialized
    assert "verdict" in receipt["fields_found"]


def test_load_outcome_evidence_recovers_structured_verdict_from_verifier_artifact() -> None:
    class _MissingRaw:
        def artifacts(self, task_id: str, repeat: int) -> list[dict[str, Any]]:
            return []

        def read_raw_record(self, run_id: str, source_ref: str) -> dict[str, Any]:
            raise SourceDataError("raw record exceeds slice limit")

    verifier_json = json.dumps({
        "evaluation_completed": True,
        "judge_score": 0.35,
        "verdict": {
            "verdict": "partial",
            "judge_score": 0.35,
            "judge_notes": "Merged PR but omitted --processes CLI flag.",
            "goal_results": [
                {"id": "goal_1", "met": False, "evidence": "--processes flag absent."},
            ],
        },
    })
    artifacts = [
        {
            "name": "evaluation-result.json",
            "kind": "data",
            "role": "verifier",
            "text": verifier_json,
        }
    ]
    evidence, receipt, raw = load_outcome_evidence_record(
        _MissingRaw(),
        {"run_id": "r1", "raw_record_ref": "artifacts/rollouts.jsonl:100"},
        artifacts,
    )
    assert raw is None
    assert receipt["status"] == "artifact_fallback"
    assert evidence["semantics"] == "judge"
    assert evidence["observed_outcome"]["judge_score"] == 0.35
    by_id = {item["id"]: item for item in evidence["items"]}
    assert "omitted --processes" in by_id["structured-verdict-notes"]["text"]
    assert by_id["verdict-goal-goal_1"]["value"]["met"] is False


def test_execution_outcome_projects_test_counts_termination_and_diagnostics() -> None:
    evidence, receipt = project_outcome_evidence({
        "reward": 0.0,
        "partial_credit": 0.5556,
        "evaluation_completed": True,
        "num_tests_passed": 5,
        "num_tests_total": 9,
        "num_tests_failed": 4,
        "num_tests_skipped": 0,
        "termination": {
            "reason": "nonzero_exit",
            "exit_code": None,
            "detail": "LimitsExceeded",
            "failure_kind": None,
            "artifacts": ["/tmp/ephemeral/agent.log"],
        },
        "verifier_diagnostics": [
            {
                "phase": "verifying",
                "subphase": "quiesce",
                "exception_type": "NonZeroAgentExitCodeError",
                "exception_message": "LimitsExceeded",
            },
            {
                "operation": "collect_hook",
                "command": "x" * 300,
                "return_code": 0,
                "golden_patch": "SECRET",
            },
            {"operation": "verifier_command", "return_code": 1, "error_type": None},
            {"operation": "verifier_test_counts", "source": "ctrf.json"},
        ],
    }, source_ref="artifacts/rollouts.jsonl:0")

    assert evidence["semantics"] == "judge"
    assert evidence["observed_outcome"]["partial_credit"] == 0.5556
    assert evidence["observed_outcome"]["num_tests_passed"] == 5
    assert evidence["observed_outcome"]["num_tests_failed"] == 4
    by_id = {item["id"]: item for item in evidence["items"]}
    exec_val = by_id["execution-summary"]["value"]
    assert exec_val["num_tests_total"] == 9
    assert exec_val["termination"] == {"reason": "nonzero_exit", "detail": "LimitsExceeded"}
    diag_val = by_id["verifier-diagnostics"]["value"]
    assert diag_val[0]["exception_message"] == "LimitsExceeded"
    assert diag_val[1]["command"].endswith("...")
    assert len(diag_val[1]["command"]) == 163
    serialized = json.dumps(evidence)
    assert "/tmp/ephemeral/agent.log" not in serialized
    assert "SECRET" not in serialized
    assert "verifier_diagnostics" in receipt["fields_found"]


def test_structured_ctrf_test_results_prioritizes_failures() -> None:
    tests = [{"name": f"test_pass_{i}", "status": "passed"} for i in range(12)]
    tests.append({
        "name": "test_critical_bug",
        "status": "failed",
        "message": "AssertionError: expected 42 got 0",
        "trace": "tests/test_app.py:88",
    })
    evidence, _receipt = project_outcome_evidence(
        {"reward": 0.0, "test_results": {"results": {"tests": tests}}},
        source_ref="artifacts/rollouts.jsonl:0",
    )
    by_id = {item["id"]: item for item in evidence["items"]}
    assert by_id["test-results-summary"]["value"]["failed_test_names"] == ["test_critical_bug"]
    assert by_id["test-result-0"]["value"]["name"] == "test_critical_bug"
    assert "expected 42" in by_id["test-result-0"]["text"]


def test_load_outcome_evidence_recovers_inline_test_counts_from_verifier_artifact() -> None:
    class _OversizedRaw:
        def read_raw_record(self, run_id: str, source_ref: str) -> dict[str, Any]:
            raise SourceDataError("raw record exceeds slice limit")

    verifier_json = json.dumps({
        "evaluation_completed": True,
        "partial_credit": 0.75,
        "num_tests_passed": 3,
        "num_tests_total": 4,
        "num_tests_failed": 1,
        "num_tests_skipped": 0,
        "termination": {"reason": "nonzero_exit", "detail": "LimitsExceeded"},
        "test_results": [
            {"name": "test_edge_case", "status": "failed", "message": "wrong output"},
            {"name": "test_basic", "status": "passed"},
        ],
    })
    evidence, receipt, raw = load_outcome_evidence_record(
        _OversizedRaw(),
        {"run_id": "r1", "raw_record_ref": "artifacts/rollouts.jsonl:999"},
        [
            {
                "name": "evaluation-result.json",
                "kind": "data",
                "role": "verifier",
                "text": verifier_json,
            }
        ],
    )
    assert raw is None
    assert receipt["status"] == "artifact_fallback"
    assert evidence["semantics"] == "judge"
    assert evidence["observed_outcome"]["num_tests_failed"] == 1
    by_id = {item["id"]: item for item in evidence["items"]}
    assert by_id["execution-summary"]["value"]["termination"]["detail"] == "LimitsExceeded"
    assert by_id["test-results-summary"]["value"]["failed_test_names"] == ["test_edge_case"]
