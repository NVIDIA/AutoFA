# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agentic taxonomy review: harness providers, evidence tools and submissions."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import threading
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest

from autofa.harness.claude_transport import CLAUDE_MAX_BUFFER_SIZE
from autofa.harness.codex_app_server import CodexAppServerError
from autofa.metrics.claude_judge import _evidence_tool_result
from autofa.taxonomy import agentic_review
from autofa.taxonomy.agentic_review import (
    AgenticClassificationProvider,
    TaxonomyEvidenceReview,
)
from autofa.taxonomy.schema import Taxonomy
from autofa.util.cancellation import Cancellation, cancellation_scope


def _taxonomy() -> Taxonomy:
    return Taxonomy.from_dict({
        "id": "test", "name": "Test", "version": "1",
        "root": {"id": "failure", "label": "Failure", "description": "Failure", "children": [
            {"id": "missing", "code": "D.1", "label": "Missing",
             "description": "Required evidence was missed."},
            {"id": "wrong", "code": "M.1", "label": "Wrong",
             "description": "The model chose an unsupported answer."},
        ]},
    })


def _diagnosis() -> dict[str, Any]:
    return {
        "observed_system_failure": "The answer was incorrect.",
        "causal_chain": [{
            "source_type": "trace_event", "event_ref": 1, "artifact_ref": None,
            "claim": "The model ignored the required value.", "evidence": "unique evidence",
        }],
        "critical_event": {
            "event_ref": 1, "failure": "Ignored required value.",
            "why_earliest_unrecovered": "No later correction occurred.",
        },
        "counterfactual_edit": {
            "target_event_ref": 1, "minimal_edit": "Use the required value.",
            "expected_effect": "The answer would be correct.", "support": "supported",
        },
        "evidence_support": "complete",
        "abstention_reason": None,
    }


INCIDENT = {"id": "rollout", "evidence": [{"observation": {"ordered_trace": [{
    "event_ref": {"event_idx": 1, "role": "assistant"}, "text": {"value": "unique evidence"},
}]}}]}


def _review(
    *,
    artifact_source: dict[str, Any] | None = None,
) -> TaxonomyEvidenceReview:
    return TaxonomyEvidenceReview(
        taxonomy=_taxonomy(), incident=INCIDENT,
        first_pass={"selected_code": "no_supported_failure"}, windows=[], episodes=[],
        artifact_source=artifact_source,
    )


def _complete(review: TaxonomyEvidenceReview, rationale: str) -> tuple[dict, dict]:
    """Read and cite the incident, record the checks and submit D.1."""
    review.read("incident", limit=20_000)
    citation = review.cite("incident", "unique evidence")
    review.update_status(
        task_context_checked=True, outcome_checked=True, recovery_checked=True,
        counterevidence_checked=True, candidate_leaves=["D.1"],
    )
    result = review.submit(selected_code="D.1", rationale=rationale, diagnosis=_diagnosis(),
                           citation_ids=[citation["citation_id"]])
    return result, citation


def test_agentic_tools_are_taxonomy_only_and_require_read_citations() -> None:
    review = _review()

    assert {spec[0] for spec in review.specs()} == {
        "evidence_overview", "read_evidence", "search_evidence", "cite_evidence",
        "trace_overview", "list_trace_events", "read_trace_event_field",
        "cite_trace_event_field", "read_trace_event_part", "cite_trace_event_part",
        "list_trace_resource", "read_trace_resource_field", "cite_trace_resource",
        "read_trace_step", "search_trace",
        "trace_context", "cite_trace", "list_artifacts", "inspect_artifact", "read_artifact",
        "view_artifact", "cite_artifact", "search_taxonomy", "update_review_status",
        "review_status", "submit_classification",
    }
    with pytest.raises(ValueError, match="requires reading"):
        review.cite("incident", "unique evidence")
    result, citation = _complete(review, "The trace directly supports D.1.")

    assert result["accepted"] is True
    assert review.submission["selected_code"] == "D.1"
    with pytest.raises(ValueError, match="already submitted"):
        review.submit(selected_code="D.1", alternatives=[], rationale="Duplicate.",
                      diagnosis=_diagnosis(), citation_ids=[citation["citation_id"]])


def test_cite_evidence_accepts_spans_across_contiguous_and_overlapping_reads() -> None:
    review = _review()
    text = review.fields["incident"]
    start = text.index("unique evidence")
    mid = start + len("unique ")

    review.read("incident", offset=0, limit=mid)
    review.read("incident", offset=mid, limit=len(text) - mid)
    contiguous = review.cite("incident", "unique evidence")

    assert contiguous["field"] == "incident"
    assert contiguous["quote"] == "unique evidence"
    assert contiguous["start"] == start
    assert contiguous["end"] == start + len("unique evidence")

    overlapping_review = _review()
    overlapping_review.read("incident", offset=mid - 3, limit=len(text) - (mid - 3))
    overlapping_review.read("incident", offset=0, limit=mid + 2)
    overlapping = overlapping_review.cite("incident", "unique evidence")

    assert overlapping["start"] == start
    assert overlapping["end"] == start + len("unique evidence")


def test_cite_evidence_rejects_spans_with_unread_gap_between_reads() -> None:
    review = _review()
    text = review.fields["incident"]
    start = text.index("unique evidence")
    mid = start + len("unique")

    review.read("incident", offset=0, limit=mid)
    review.read("incident", offset=mid + 1, limit=len(text) - (mid + 1))
    review.read("first_pass", offset=0, limit=len(review.fields["first_pass"]))

    with pytest.raises(ValueError, match="requires reading"):
        review.cite("incident", "unique evidence")


def test_cite_evidence_does_not_store_citation_when_record_fails(monkeypatch) -> None:
    review = _review()
    review.read("incident", limit=20_000)
    original_record = review._record
    monkeypatch.setattr(
        review,
        "_record",
        lambda name, args, result: original_record(name, args, result, max_bytes=32),
    )

    with pytest.raises(ValueError, match="narrow the request"):
        review.cite("incident", "unique evidence")

    assert review.citations == {}


def test_search_evidence_stops_after_a_partial_page() -> None:
    result = _review().search("incident", "unique evidence", limit=20)

    assert len(result["matches"]) == 1
    assert result["next_offset"] is None


def test_search_evidence_schema_documents_limit_bounds() -> None:
    review = _review()
    search_spec = next(spec for spec in review.specs() if spec[0] == "search_evidence")
    limit_schema = search_spec[2]["properties"]["limit"]

    assert limit_schema["type"] == "integer"
    assert limit_schema["minimum"] == 1
    assert limit_schema["maximum"] == 100
    assert "matches" in limit_schema["description"]
    assert "not characters" in limit_schema["description"]

    assert len(review.search("incident", "unique evidence", limit=1)["matches"]) == 1
    assert len(review.search("incident", "unique evidence", limit=100)["matches"]) == 1
    with pytest.raises(ValueError, match="between 1 and 100"):
        review.search("incident", "unique evidence", limit=0)
    with pytest.raises(ValueError, match="between 1 and 100"):
        review.search("incident", "unique evidence", limit=101)


def test_agentic_trace_tools_reuse_normalized_evalrdl_navigation() -> None:
    def event(index, kind, role, text, lane=""):
        return {"event_idx": index, "lane": lane, "kind": kind, "role": role,
                "parts": [{"part_idx": 0, "text": text}]}

    source = {"trace": {
        "evidence_scope": {"identity": "evalrdl_tables_v1", "event_lane": ""},
        "execution": {
            "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
            "events": [event(0, "message", "user", "task"),
                       event(1, "message", "assistant", "wrong branch"),
                       event(2, "tool_result", "tool", "failed"),
                       event(1, "message", "assistant", "auxiliary fact", "worker")],
            "tool_calls": [{"event_idx": 1, "call_idx": 0, "tool_name": "test",
                            "args_full": "{}", "result_event_idx": 2}],
            "attempts": [{"attempt_idx": 0, "error": "retry detail"}],
            "artifacts": [], "tool_definitions": [], "provenance": [],
            "relations": [], "prompt_messages": [
                {"msg_hash": "prompt-hash", "msg_json": "exact prompt"}
            ], "prompt_summaries": [{
                "summary": "bounded prompt summary",
                "kept": [{"content": "large nested value" * 100} for _ in range(20)],
            }],
        },
        "steps": [
            {"step_id": 0, "source": "user", "message": "task"},
            {"step_id": 1, "source": "assistant", "reasoning_content": "wrong branch",
             "message": "trying", "tool_calls": [{"name": "test", "arguments": {}}]},
            {"step_id": 2, "source": "tool", "observation": "failed", "paired_event_idx": 1},
        ],
    }}
    review = _review(artifact_source=source)

    overview = review.trace_overview()
    assert overview["resources"]["events"] == 4
    assert overview["resources"]["steps"] == 3
    assert review.list_trace_events()["events"][1]["event_idx"] == 1
    hit = review.search_trace("wrong branch")["matches"][0]
    assert hit["step_index"] == 2
    assert hit["source_event"]["event_idx"] == 1
    assert len(review.trace_context(2)["events"]) == 3
    event_read = review.read_trace_event_part("worker", 1, 0)
    assert event_read["text"] == "auxiliary fact"
    read = review.read_trace_step(2, "reasoning")
    assert read["text"] == "wrong branch"
    citation = review.cite_trace(2, "reasoning", "wrong branch")
    assert citation["source_event"]["event_idx"] == 1
    event_citation = review.cite_trace_event_part("worker", 1, 0, "auxiliary fact")
    assert event_citation["lane"] == "worker"
    assert event_citation["field"] == "text"
    event_field = review.read_trace_event_field("worker", 1, "kind")
    assert event_field["text"] == "message"
    with pytest.raises(ValueError, match="available: event_idx, lane, kind, role"):
        review.read_trace_event_field("worker", 1, "tool_calls")
    field_citation = review.cite_trace_event_field(
        "worker", 1, "kind", "message"
    )
    assert field_citation["kind"] == "trace_event_field"
    assert review.list_trace_resource("prompt_messages")["total"] == 1
    nested = review.list_trace_resource("prompt_summaries")["rows"][0]["kept"]
    assert nested["truncated"] is True
    assert nested["characters"] > 500
    resource_read = review.read_trace_resource_field(
        "prompt_messages", 0, "msg_json"
    )
    assert resource_read["text"] == "exact prompt"
    resource_citation = review.cite_trace_resource(
        "prompt_messages", 0, "msg_json", "exact prompt"
    )
    assert resource_citation["resource"] == "prompt_messages"


def test_read_trace_step_schema_constraints_match_server_validation() -> None:
    source = {"trace": {
        "execution": {
            "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
            "events": [],
            "artifacts": [],
        },
        "steps": [
            {
                "step_id": 0,
                "source": "assistant",
                "reasoning_content": "plan",
                "message": "answer",
                "observation": "result",
                "tool_calls": [{"name": "search", "arguments": {"q": "x"}}],
                "metadata": {"turn": 1},
                "parts": [{"type": "text", "text": "answer"}],
            }
        ],
    }}
    review = _review(artifact_source=source)
    read_spec = next(spec for spec in review.specs() if spec[0] == "read_trace_step")
    schema = read_spec[2]
    props = schema["properties"]

    assert schema["required"] == ["step_index", "field"]
    assert schema["additionalProperties"] is False
    assert props["field"]["type"] == "string"
    assert props["field"]["enum"] == list(agentic_review.TRACE_STEP_FIELDS)
    assert "tool:<index>" in props["field"]["description"]
    assert "tool_calls" in props["field"]["description"]
    assert "tool_calls" in read_spec[1]
    assert "tool:<index>" in read_spec[1]

    cite_spec = next(spec for spec in review.specs() if spec[0] == "cite_trace")
    cite_props = cite_spec[2]["properties"]
    assert cite_props["step_index"] == {"type": "integer", "minimum": 1}
    assert cite_props["field"] == {
        "type": "string",
        "enum": list(agentic_review.TRACE_STEP_FIELDS),
    }
    assert cite_props["offset"] == {"type": "integer", "minimum": 0}
    assert props["field"]["enum"] == [
        "reasoning", "message", "observation", "tool_calls", "metadata", "parts",
    ]
    assert props["step_index"] == {"type": "integer", "minimum": 1}
    assert props["offset"] == {"type": "integer", "minimum": 0}
    assert props["limit"] == {"type": "integer", "minimum": 1, "maximum": 20_000}

    for field_name in props["field"]["enum"]:
        result = review.read_trace_step(
            step_index=props["step_index"]["minimum"],
            field=field_name,
            offset=props["offset"]["minimum"],
            limit=props["limit"]["maximum"],
        )
        assert result["field"] == field_name
        assert result["step_index"] == 1

    assert review.read_trace_step(1, "message", offset=0, limit=1)["text"] == "a"

    with pytest.raises(ValueError, match="field must be reasoning, message, observation"):
        review.read_trace_step(1, "unknown")
    with pytest.raises(ValueError, match="use 'tool_calls' for 'tool:<index>' sections"):
        review.read_trace_step(1, "tool:0")
    with pytest.raises(ValueError, match="use 'tool_calls' for 'tool:<index>' sections"):
        review.read_trace_step(1, "tool")
    with pytest.raises(ValueError, match="step_index must be a positive integer"):
        review.read_trace_step(0, "message")
    with pytest.raises(ValueError, match="offset must be a non-negative integer"):
        review.read_trace_step(1, "message", offset=-1)
    with pytest.raises(ValueError, match="limit must be an integer between 1 and 20000"):
        review.read_trace_step(1, "message", limit=0)
    with pytest.raises(ValueError, match="limit must be an integer between 1 and 20000"):
        review.read_trace_step(1, "message", limit=20_001)


def test_list_trace_events_summarizes_large_nested_event_fields() -> None:
    source = {"trace": {
        "execution": {
            "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
            "events": [{
                "event_idx": 0,
                "lane": "",
                "kind": "model_call",
                "event_text": {"request_messages": "x" * 5_000_000},
                "parts": [],
            }],
            "artifacts": [],
        },
        "steps": [],
    }}

    review = _review(artifact_source=source)
    event = review.list_trace_events()["events"][0]

    assert event["event_text"]["truncated"] is True
    assert event["event_text"]["characters"] > 5_000_000
    assert len(event["event_text"]["preview"]) == 500
    exact = review.read_trace_event_field("", 0, "event_text", limit=20_000)
    assert exact["text"].startswith('{"request_messages":"')
    assert exact["next_offset"] == 20_000


def test_list_trace_events_records_receipts_only_for_non_truncated_parts() -> None:
    exact_boundary = "a" * 500
    truncated_text = "b" * 501
    source = {"trace": {
        "execution": {
            "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
            "events": [
                {
                    "event_idx": 0,
                    "lane": "",
                    "kind": "message",
                    "role": "assistant",
                    "parts": [
                        {"part_idx": 0, "text": "short exact text"},
                        {"text": exact_boundary},
                        {"part_idx": 2, "value": {"k": "v"}},
                        {"part_idx": 3, "text": ""},
                    ],
                },
                {
                    "event_idx": 1,
                    "lane": "worker",
                    "kind": "message",
                    "role": "assistant",
                    "parts": [{"part_idx": 0, "text": truncated_text}],
                },
                {
                    "step_index": 1,
                    "parts": [{"part_idx": 0, "text": "missing lane and event_idx"}],
                },
            ],
            "artifacts": [],
        },
        "steps": [],
    }}

    review = _review(artifact_source=source)
    listed = review.list_trace_events()

    assert listed["events"][0]["parts"][0]["truncated"] is False
    assert listed["events"][0]["parts"][1]["truncated"] is False
    assert listed["events"][1]["parts"][0]["truncated"] is True
    assert review.trace_reads == [
        {
            "kind": "event_part",
            "lane": "",
            "event_idx": 0,
            "part_idx": 0,
            "field": "text",
            "start": 0,
            "end": len("short exact text"),
            "sha256": hashlib.sha256(b"short exact text").hexdigest(),
            "source": "list_trace_events",
        },
        {
            "kind": "event_part",
            "lane": "",
            "event_idx": 0,
            "part_idx": 1,
            "field": "text",
            "start": 0,
            "end": 500,
            "sha256": hashlib.sha256(exact_boundary.encode("utf-8")).hexdigest(),
            "source": "list_trace_events",
        },
        {
            "kind": "event_part",
            "lane": "",
            "event_idx": 0,
            "part_idx": 2,
            "field": "value",
            "start": 0,
            "end": len('{"k":"v"}'),
            "sha256": hashlib.sha256(b'{"k":"v"}').hexdigest(),
            "source": "list_trace_events",
        },
    ]

    # Listing the same page again does not duplicate existing preview receipts.
    review.list_trace_events()
    assert len(review.trace_reads) == 3

    # Non-truncated parts (including exact 500-char, default part_idx, and value field)
    # can be cited immediately without read_trace_event_part.
    short_cite = review.cite_trace_event_part("", 0, 0, "short exact text")
    assert short_cite["kind"] == "trace_event_part"
    boundary_cite = review.cite_trace_event_part("", 0, 1, exact_boundary)
    assert boundary_cite["end"] == 500
    value_cite = review.cite_trace_event_part("", 0, 2, '{"k":"v"}', field="value")
    assert value_cite["field"] == "value"

    # Truncated parts (>500 chars) are still rejected until read_trace_event_part is called.
    with pytest.raises(ValueError, match="exact event part quote was not read"):
        review.cite_trace_event_part("worker", 1, 0, "b" * 20)

    status_before_explicit = review.status()
    assert status_before_explicit["trace_reads"] == []
    assert status_before_explicit["listed_part_receipts"] == 3

    review.read_trace_event_part("worker", 1, 0)
    truncated_cite = review.cite_trace_event_part("worker", 1, 0, "b" * 20)
    assert truncated_cite["lane"] == "worker"
    assert truncated_cite["end"] == 20

    status_after_explicit = review.status()
    assert len(status_after_explicit["trace_reads"]) == 1
    assert status_after_explicit["trace_reads"][0]["lane"] == "worker"
    assert "source" not in status_after_explicit["trace_reads"][0]
    assert status_after_explicit["listed_part_receipts"] == 3


def test_list_trace_events_dedupes_explicit_reads_and_keeps_review_status_bounded() -> None:
    events = [
        {
            "event_idx": idx,
            "lane": "",
            "kind": "message",
            "role": "assistant",
            "parts": [
                {"part_idx": 0, "text": f"event {idx} part 0"},
                {"part_idx": 1, "text": f"event {idx} part 1"},
            ],
        }
        for idx in range(60)
    ]
    source = {"trace": {
        "execution": {
            "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
            "events": events,
            "artifacts": [],
        },
        "steps": [],
    }}

    review = _review(artifact_source=source)
    review.read_trace_event_part("", 0, 0)
    review.list_trace_events(offset=0, limit=60)

    # Event 0 part 0 was already explicitly read, so listing must not duplicate it.
    assert len(review.trace_reads) == 120
    explicit_reads = [r for r in review.trace_reads if r.get("source") != "list_trace_events"]
    listed_reads = [r for r in review.trace_reads if r.get("source") == "list_trace_events"]
    assert len(explicit_reads) == 1
    assert len(listed_reads) == 119

    status = review.status()
    assert status["trace_reads"] == explicit_reads
    assert status["listed_part_receipts"] == 119
    assert review.cite_trace_event_part("", 59, 1, "event 59 part 1")["event_idx"] == 59


def test_list_trace_events_does_not_record_receipts_on_oversized_response(monkeypatch) -> None:
    source = {"trace": {
        "execution": {
            "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
            "events": [{
                "event_idx": 0,
                "lane": "",
                "kind": "message",
                "parts": [{"part_idx": 0, "text": "short exact text"}],
            }],
            "artifacts": [],
        },
        "steps": [],
    }}
    review = _review(artifact_source=source)
    original_record = review._record
    monkeypatch.setattr(
        review,
        "_record",
        lambda name, args, result: original_record(name, args, result, max_bytes=32),
    )

    with pytest.raises(ValueError, match="narrow the request"):
        review.list_trace_events()

    assert review.trace_reads == []


def test_read_trace_event_field_description_avoids_stripped_trace_only_fields() -> None:
    from autofa.detectors.evidence import project_artifact_source

    raw_source = {
        "trace": {
            "execution": {
                "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
                "events": [
                    {
                        "event_idx": 0,
                        "lane": "",
                        "kind": "message",
                        "role": "assistant",
                        "event_text": {"request_messages": "internal snapshot"},
                        "metadata": {"provider": "test"},
                        "parts": [{"part_idx": 0, "text": "visible event content"}],
                    }
                ],
                "tool_calls": [
                    {
                        "event_idx": 0,
                        "call_idx": 0,
                        "tool_name": "run_shell",
                        "args": {"cmd": "ls"},
                    }
                ],
                "artifacts": [],
            },
            "steps": [],
        }
    }
    projected = project_artifact_source(raw_source, scope="trace_only")
    review = _review(artifact_source=projected)
    _name, description, schema, _fn = next(
        spec for spec in review.specs() if spec[0] == "read_trace_event_field"
    )

    assert "event_text" not in description
    assert "metadata" not in description
    assert "list_trace_resource" not in description
    assert "list_trace_events" in description
    assert "read_trace_event_part" in description
    assert "read_trace_step" in description
    assert "tool_calls" not in agentic_review.TRACE_RESOURCE_NAMES
    assert schema["required"] == ["lane", "event_idx", "field"]
    assert set(schema["properties"]) == {"lane", "event_idx", "field", "offset", "limit"}

    listed = review.list_trace_events()["events"][0]
    assert "event_text" not in listed
    assert "metadata" not in listed
    assert review.read_trace_event_field("", 0, "kind")["text"] == "message"
    assert review.read_trace_event_part("", 0, 0)["text"] == "visible event content"
    with pytest.raises(ValueError, match="event has no field 'event_text'"):
        review.read_trace_event_field("", 0, "event_text")
    with pytest.raises(ValueError, match="event has no field 'metadata'"):
        review.read_trace_event_field("", 0, "metadata")


def test_agentic_tool_results_fail_closed_before_transport_overflow() -> None:
    review = _review()

    with pytest.raises(ValueError, match="narrow the request"):
        review._record(
            "oversized_test",
            {},
            {"value": "x" * (agentic_review.MAX_AGENTIC_TOOL_RESULT_BYTES + 1)},
        )

    assert review.tool_calls == []


def test_malformed_tool_arguments_explain_signature_without_spending_budget() -> None:
    review = _review()
    review.max_tool_calls = 1
    tools = {name: callback for name, _, _, callback in review.specs()}

    with pytest.raises(
        agentic_review.ToolArgumentError, match="accepted arguments: field, offset, limit"
    ):
        tools["read_evidence"](field="incident", kind="text")

    assert review.evidence_tool_calls == 0
    assert review.budget_exhausted is False
    assert review.tool_calls[-1]["error_type"] == "ToolArgumentError"
    assert review.tool_calls[-1]["argument_names"] == ["field", "kind"]
    with pytest.raises(ValueError, match="query must be text"):
        tools["search_taxonomy"](query=None)


def test_agentic_artifact_tools_read_view_and_cite_verified_evidence(monkeypatch) -> None:
    source = {"trace": {"execution": {
        "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
        "source": {"kind": "trace_api", "base_url": "https://data.example"},
        "artifacts": [{
            "artifact_idx": 2, "name": "failure.pdf", "role": "verifier",
            "text": "secret extracted text", "data_url": "data:image/png;base64,U0VDUkVU",
            "download_url": "https://data.example/secret", "path": "/tmp/secret",
        }],
        "events": [],
    }}}
    review = _review(artifact_source=source)
    artifact_sha = "a" * 64
    identity = {"run_id": "run", "task_id": "task", "repeat": 0, "artifact_idx": 2}
    monkeypatch.setattr("autofa.trace.artifact", lambda item, artifact_idx: {
        "status": "available", "verified": True, "sha256": artifact_sha,
        "source_identity": identity, "transform_version": "v1",
        "segments": [{"locator": "page:1", "text": "exact verifier failure"}], "complete": True,
    })
    image = b"image"
    image_sha = hashlib.sha256(image).hexdigest()

    def rendered(render_sha):
        return lambda item, artifact_idx, page=1: {
            "status": "available", "verified": True, "artifact_sha256": artifact_sha,
            "sha256": render_sha, "source_identity": identity, "transform_version": "v1",
            "locator": f"page:{page}",
            "data_url": "data:image/png;base64," + base64.b64encode(image).decode(),
        }

    monkeypatch.setattr("autofa.trace.artifact_image", rendered(image_sha))

    listed = review.list_artifacts()["artifacts"][0]
    assert listed["artifact_idx"] == 2
    assert {"text", "data_url", "download_url", "path"}.isdisjoint(listed)
    inspection = review.inspect_artifact(2)
    assert "text" not in inspection["segments"][0]
    assert inspection["segments"][0]["total_characters"] == 22
    read = review.read_artifact(2, "page:1")
    assert read["text"] == "exact verifier failure"
    text_citation = review.cite_artifact(2, "page:1", quote="verifier failure")
    image = b"i" * (agentic_review.MAX_AGENTIC_TOOL_RESULT_BYTES + 1)
    image_sha = hashlib.sha256(image).hexdigest()
    monkeypatch.setattr("autofa.trace.artifact_image", rendered(image_sha))
    viewed = review.view_artifact(2)
    assert viewed["receipt"]["sha256"] == image_sha
    image_citation = review.cite_artifact(2, "page:1")

    assert text_citation["artifact_idx"] == 2
    assert image_citation["kind"] == "image"
    assert review.artifact_pins[2]["sha256"] == artifact_sha
    monkeypatch.setattr("autofa.trace.artifact_image", rendered("0" * 64))
    with pytest.raises(ValueError, match="changed during this review"):
        review.view_artifact(2)


def test_read_artifact_schema_bounds_and_verbatim_locator_guidance() -> None:
    review = _review()
    _name, description, schema, _callback = next(
        spec for spec in review.specs() if spec[0] == "read_artifact"
    )

    assert "inspect_artifact" in description
    assert "verbatim" in description
    for guessed in ('"text"', '"full"', '"content"'):
        assert guessed in description

    locator_schema = schema["properties"]["locator"]
    assert locator_schema["type"] == "string"
    assert "inspect_artifact" in locator_schema["description"]
    assert "verbatim" in locator_schema["description"]
    for guessed in ('"text"', '"full"', '"content"'):
        assert guessed in locator_schema["description"]

    offset_schema = schema["properties"]["offset"]
    assert offset_schema["type"] == "integer"
    assert offset_schema["minimum"] == 0

    limit_schema = schema["properties"]["limit"]
    assert limit_schema["type"] == "integer"
    assert limit_schema["minimum"] == 1
    assert limit_schema["maximum"] == 20_000


def test_read_artifact_enforces_schema_bounds_and_reports_available_locators(
    monkeypatch,
) -> None:
    source = {"trace": {"execution": {
        "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
        "source": {"kind": "trace_api", "base_url": "https://data.example"},
        "artifacts": [{"artifact_idx": 2, "name": "failure.pdf", "role": "verifier"}],
        "events": [],
    }}}
    review = _review(artifact_source=source)
    artifact_sha = "a" * 64
    identity = {"run_id": "run", "task_id": "task", "repeat": 0, "artifact_idx": 2}
    segments = [{"locator": f"page:{idx}", "text": f"content {idx}"} for idx in range(1, 13)]
    monkeypatch.setattr("autofa.trace.artifact", lambda item, artifact_idx: {
        "status": "available", "verified": True, "sha256": artifact_sha,
        "source_identity": identity, "transform_version": "v1",
        "segments": segments, "complete": True,
    })

    _name, _description, schema, _callback = next(
        spec for spec in review.specs() if spec[0] == "read_artifact"
    )
    limit_min = schema["properties"]["limit"]["minimum"]
    limit_max = schema["properties"]["limit"]["maximum"]
    offset_min = schema["properties"]["offset"]["minimum"]

    with pytest.raises(ValueError, match="limit must be an integer between 1 and 20000"):
        review.read_artifact(2, "page:1", limit=limit_min - 1)
    with pytest.raises(ValueError, match="limit must be an integer between 1 and 20000"):
        review.read_artifact(2, "page:1", limit=limit_max + 1)
    with pytest.raises(ValueError, match="offset must be a non-negative integer"):
        review.read_artifact(2, "page:1", offset=offset_min - 1)

    assert review.read_artifact(2, "page:1", offset=offset_min, limit=limit_min)["text"] == "c"
    assert (
        review.read_artifact(2, "page:1", offset=offset_min, limit=limit_max)["text"]
        == "content 1"
    )

    with pytest.raises(
        ValueError,
        match=(
            r"artifact locator is unavailable or ambiguous; "
            r"call inspect_artifact first and copy a locator verbatim "
            r"\(available: page:1, page:2, .*, page:10 \(\+2 more\)\)"
        ),
    ):
        review.read_artifact(2, "text")

    empty_review = _review(artifact_source=source)
    monkeypatch.setattr("autofa.trace.artifact", lambda item, artifact_idx: {
        "status": "available", "verified": True, "sha256": artifact_sha,
        "source_identity": identity, "transform_version": "v1",
        "segments": [], "complete": True,
    })
    with pytest.raises(
        ValueError,
        match=(
            r"^artifact locator is unavailable or ambiguous; "
            r"call inspect_artifact first and copy a locator verbatim$"
        ),
    ):
        empty_review.read_artifact(2, "full")


def test_agentic_submission_requires_completed_evidence_checks() -> None:
    review = _review()
    review.read("incident", limit=20_000)
    citation = review.cite("incident", "unique evidence")

    with pytest.raises(ValueError, match="complete task context"):
        review.submit(selected_code="D.1", rationale="The cited event supports D.1.",
                      diagnosis=_diagnosis(), citation_ids=[citation["citation_id"]])


def test_codex_preflight_fails_closed_on_authentication_error(monkeypatch) -> None:
    monkeypatch.setattr("autofa.harness.model_catalog._find_codex_cli",
                        lambda cli_path: "/usr/bin/codex")
    monkeypatch.setattr("autofa.harness.settings._authentication_status",
                        lambda cli_path, harness: "not signed in")

    with pytest.raises(agentic_review.HarnessNotFoundError, match="not signed in"):
        agentic_review._preflight_harness("codex", None)


def test_codex_preflight_uses_endpoint_without_checking_login(monkeypatch) -> None:
    from autofa.llm.endpoints import LLMEndpoint

    monkeypatch.setattr("autofa.harness.model_catalog._find_codex_cli",
                        lambda cli_path: "/usr/bin/codex")
    monkeypatch.setattr(
        "autofa.harness.settings._authentication_status",
        lambda *args: pytest.fail("Endpoint mode must not run codex login status"),
    )
    endpoint = LLMEndpoint("http://localhost:8000/v1", "none", "", {})

    assert agentic_review._preflight_harness("codex", None, endpoint=endpoint) == "/usr/bin/codex"

    missing_env = "MISSING_TAXONOMY_ENDPOINT_ENV"
    monkeypatch.delenv(missing_env, raising=False)
    missing = LLMEndpoint("https://gateway.example/v1", missing_env, "", {})
    with pytest.raises(agentic_review.HarnessNotFoundError, match=missing_env):
        agentic_review._preflight_harness("codex", None, endpoint=missing)


def test_claude_accepts_semantic_submission_despite_generic_error_flag() -> None:
    assert not agentic_review._claude_result_incomplete(
        subtype="success", is_error=True, submitted=True
    )
    assert agentic_review._claude_result_incomplete(
        subtype="success", is_error=True, submitted=False
    )
    assert not agentic_review._claude_result_incomplete(
        subtype="error", is_error=False, submitted=True
    )


def _codex(monkeypatch, tmp_path, review, run_codex_turn, **kwargs) -> dict:
    monkeypatch.setattr("autofa.harness.codex_app_server.run_codex_turn", run_codex_turn)
    return asyncio.run(agentic_review._run_codex(
        prompt="review", system_prompt="system", review=review, model="judge-model",
        cli_path="codex", effort="medium", directory=tmp_path, **kwargs,
    ))


def _codex_turn(
    status: str,
    error: str | None = None,
    usage: dict | None = None,
    *,
    error_code: str | None = None,
    retryable: bool = False,
):
    return SimpleNamespace(status=status, error=error, thread_id="thread", turn_id="turn",
                           usage=usage or {}, error_code=error_code, retryable=retryable)


def _track_overview_threads(review: TaxonomyEvidenceReview) -> list:
    threads = []
    overview = review.overview

    def tracked_overview():
        threads.append(threading.current_thread())
        return overview()

    review.overview = tracked_overview
    return threads


def test_codex_review_uses_the_configured_agentic_budget(monkeypatch, tmp_path) -> None:
    captured = {}
    review = _review()
    tool_threads = _track_overview_threads(review)

    async def run_codex_turn(**kwargs):
        captured.update(kwargs)
        await kwargs["call_tool"]("evidence_overview", {})
        return _codex_turn("completed")

    result = _codex(monkeypatch, tmp_path, review, run_codex_turn)

    assert result["status"] == "completed"
    assert captured.get("max_tool_calls") is None
    assert captured["timeout_s"] == agentic_review.AGENTIC_SESSION_TIMEOUT_SECONDS
    assert tool_threads and tool_threads[0] is not threading.main_thread()


def test_codex_keeps_a_valid_submission_after_a_terminal_limit(monkeypatch, tmp_path) -> None:
    async def run_codex_turn(**kwargs):
        return _codex_turn("max_tool_calls", "tool call limit reached", {"input_tokens": 10})

    review = _review()
    with pytest.raises(RuntimeError, match="agentic taxonomy classification"):
        _codex(monkeypatch, tmp_path, review, run_codex_turn, mode="classification")
    review.submission = {"selected_code": "D.1"}
    result = _codex(monkeypatch, tmp_path, review, run_codex_turn)

    assert result["status"] == "max_tool_calls"
    assert result["usage"] == {"input_tokens": 10}


def test_codex_promotes_retryable_turn_failure(monkeypatch, tmp_path) -> None:
    async def run_codex_turn(**kwargs):
        return _codex_turn(
            "failed",
            "transport closed",
            error_code="transportClosed",
            retryable=True,
        )

    with pytest.raises(CodexAppServerError) as caught:
        _codex(
            monkeypatch,
            tmp_path,
            _review(),
            run_codex_turn,
            mode="classification",
        )

    assert caught.value.code == "transportClosed"
    assert caught.value.retryable


@pytest.mark.parametrize("max_turns", [12, None])
def test_restricted_codex_session_restarts_with_clean_receipts(
    monkeypatch, tmp_path, max_turns
) -> None:
    review = _review()
    attempts = 0

    async def flaky_codex(**kwargs):
        nonlocal attempts
        attempts += 1
        active_review = kwargs["review"]
        if attempts == 1:
            active_review.trace_reads.append({"kind": "partial"})
            active_review.tool_calls.append({"name": "partial"})
            active_review.evidence_tool_calls += 1
            error = CodexAppServerError({"code": "transportClosed"})
            error.usage = {"input_tokens": 5}
            raise error
        assert active_review.trace_reads == []
        assert active_review.tool_calls == [{
            "name": "partial",
            "discarded_transport_attempt": True,
        }]
        return {
            "session_id": "session",
            "status": "completed",
            "usage": {"input_tokens": 7},
        }

    monkeypatch.setattr(agentic_review, "_run_codex", flaky_codex)
    monkeypatch.setattr(agentic_review, "autofa_home", lambda: tmp_path)
    monkeypatch.setattr(agentic_review, "_codex_transport_retry_delay", lambda *_: 0)

    result = asyncio.run(agentic_review._run_restricted_session_async(
        harness="codex",
        prompt="review",
        system_prompt="system",
        review=review,
        model="judge-model",
        cli_path="codex",
        effort="medium",
        thinking=None,
        thinking_budget_tokens=None,
        max_turns=max_turns,
    ))

    assert attempts == 2
    assert review.max_tool_calls == max_turns
    assert review.evidence_tool_calls == 1
    assert result["usage"] == {"input_tokens": 12}
    assert result["transport_attempts"] == 2
    assert result["transport_restarts"] == 1


def test_codex_transport_retry_cannot_reset_exhausted_tool_budget(
    monkeypatch, tmp_path
) -> None:
    review = _review()
    attempts = 0

    async def failed_codex(**kwargs):
        nonlocal attempts
        attempts += 1
        kwargs["review"].evidence_tool_calls += 1
        raise CodexAppServerError({"code": "transportClosed"})

    monkeypatch.setattr(agentic_review, "_run_codex", failed_codex)
    monkeypatch.setattr(agentic_review, "autofa_home", lambda: tmp_path)

    with pytest.raises(RuntimeError, match="exhausting the taxonomy tool budget"):
        asyncio.run(agentic_review._run_restricted_session_async(
            harness="codex",
            prompt="review",
            system_prompt="system",
            review=review,
            model="judge-model",
            cli_path="codex",
            effort="medium",
            thinking=None,
            thinking_budget_tokens=None,
            max_turns=1,
        ))

    assert attempts == 1


def test_spent_evidence_budget_still_allows_citation_and_submission() -> None:
    review = _review()
    review.max_tool_calls = 1
    tools = {name: fn for name, _description, _schema, fn in review.specs()}

    tools["read_evidence"](field="incident", limit=20_000)
    refused = _evidence_tool_result("search_taxonomy", tools["search_taxonomy"], {})
    citation = tools["cite_evidence"](field="incident", quote="unique evidence")
    tools["update_review_status"](
        task_context_checked=True, outcome_checked=True, recovery_checked=True,
        counterevidence_checked=True, candidate_leaves=["D.1"],
    )
    tools["submit_classification"](
        selected_code="D.1", rationale="Supported.", diagnosis=_diagnosis(),
        citation_ids=[citation["citation_id"]],
    )

    assert refused["isError"]
    assert "Evidence budget spent (1 calls)" in refused["content"][0]["text"]
    assert review.submission["selected_code"] == "D.1"
    assert review.evidence_tool_calls == 1
    assert review.total_tool_calls == 5
    assert review.budget_exhausted
    assert [call.get("error_type") for call in review.tool_calls] == [
        None, "EvidenceBudgetExhausted", None, None, None,
    ]


def test_unlimited_review_still_counts_investigation_calls() -> None:
    review = _review()
    tools = {name: fn for name, _description, _schema, fn in review.specs()}

    tools["evidence_overview"]()
    tools["read_evidence"](field="incident", limit=20_000)
    tools["cite_evidence"](field="incident", quote="unique evidence")

    assert review.max_tool_calls is None
    assert review.evidence_tool_calls == 2
    assert review.total_tool_calls == 3


def test_budget_spent_before_any_read_still_allows_insufficient_evidence_abstention() -> None:
    review = _review()
    review.max_tool_calls = 1
    tools = {name: fn for name, _description, _schema, fn in review.specs()}

    tools["evidence_overview"]()
    with pytest.raises(agentic_review.EvidenceBudgetExhausted):
        tools["read_evidence"](field="incident")
    tools["update_review_status"](
        task_context_checked=True, outcome_checked=True, recovery_checked=True,
        counterevidence_checked=True, candidate_leaves=[agentic_review.NO_FAILURE_CODE],
    )
    submit = {
        "selected_code": agentic_review.NO_FAILURE_CODE,
        "rationale": "The budget ran out before any evidence could be read.",
        "diagnosis": _diagnosis(),
        "citation_ids": [],
    }
    with pytest.raises(ValueError, match="requires inspected evidence"):
        tools["submit_classification"](**submit, abstention_reason="missing_observability")
    tools["submit_classification"](**submit, abstention_reason="insufficient_evidence")

    assert review.submission["selected_code"] == agentic_review.NO_FAILURE_CODE


def _claude(monkeypatch, tmp_path, review, *, query, tool, options, result) -> dict:
    import claude_agent_sdk  # Imported lazily: the SDK is slow to import.

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", options)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", result)
    monkeypatch.setattr(claude_agent_sdk, "SystemMessage", type("System", (), {}))
    monkeypatch.setattr(claude_agent_sdk, "create_sdk_mcp_server", lambda **kwargs: kwargs)
    monkeypatch.setattr(claude_agent_sdk, "query", query)
    monkeypatch.setattr(claude_agent_sdk, "tool", tool)
    return asyncio.run(agentic_review._run_claude(
        prompt="review", system_prompt="system", review=review, model="judge-model",
        cli_path="claude", effort="medium", thinking=None, thinking_budget_tokens=None,
        directory=tmp_path,
    ))


def test_claude_tools_run_outside_the_event_loop(monkeypatch, tmp_path) -> None:
    exposed = {}
    captured = {}
    review = _review()
    tool_threads = _track_overview_threads(review)

    class Result:
        subtype = "success"
        is_error = False
        session_id = "session"
        stop_reason = "end_turn"
        num_turns = 1
        usage = {}
        total_cost_usd = 0
        errors = []
        terminal_reason = None

    def tool(name, description, schema):
        def decorate(fn):
            exposed[name] = fn
            return fn

        return decorate

    async def query(**kwargs):
        await exposed["evidence_overview"]({})
        yield Result()

    def options(**kwargs):
        captured.update(kwargs)
        return kwargs

    result = _claude(monkeypatch, tmp_path, review, query=query, tool=tool, options=options,
                     result=Result)

    assert result["status"] == "success"
    assert "max_turns" not in captured
    assert captured["max_buffer_size"] == CLAUDE_MAX_BUFFER_SIZE
    assert tool_threads and tool_threads[0] is not threading.main_thread()


def test_claude_keeps_a_valid_submission_after_session_timeout(monkeypatch, tmp_path) -> None:
    review = _review()

    async def query(**_kwargs):
        review.submission = {"selected_code": "D.1"}
        await asyncio.Event().wait()
        yield  # pragma: no cover

    monkeypatch.setattr(agentic_review, "AGENTIC_SESSION_TIMEOUT_SECONDS", 0.001)

    result = _claude(monkeypatch, tmp_path, review, query=query,
                     tool=lambda *_: (lambda fn: fn), options=lambda **kwargs: kwargs,
                     result=type("Result", (), {}))

    assert result["status"] == "timeout"


def test_restricted_session_honors_batch_cancellation(monkeypatch) -> None:
    async def never_finishes(**kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(agentic_review, "_run_restricted_session_async", never_finishes)
    cancellation = Cancellation()
    cancellation.cancel()

    with cancellation_scope(cancellation), pytest.raises(asyncio.CancelledError):
        agentic_review._run_restricted_session()


def _provider(runner) -> AgenticClassificationProvider:
    return AgenticClassificationProvider(
        harness="codex", model="judge-model", cli_path="codex", effort="medium",
        thinking=None, thinking_budget_tokens=None, max_turns=12, runner=runner,
    )


def test_agentic_provider_returns_harness_and_tool_receipts() -> None:
    first_pass = {"selected_code": "D.1", "selected_episode_id": "e2",
                  "diagnosis": {"critical_event": {"event_ref": 473}}}
    episodes = [{"episode_id": "e2", "leaf_code": "D.1", "first_event_idx": 417,
                 "last_event_idx": 473, "status": "open_primary"}]

    def runner(**kwargs):
        assert kwargs["mode"] == "review"
        review = kwargs["review"]
        # The evidence overview starts with the complete phase-one findings.
        overview = review.overview()
        assert overview["phase_one"]["proposal"] == first_pass
        assert overview["phase_one"]["episodes"] == episodes
        _complete(review, "The cited event is the earliest unrecovered failure.")
        return {"session_id": "session", "usage": {"input_tokens": 10}}

    result = _provider(runner).review(
        taxonomy=_taxonomy(), incident=INCIDENT, first_pass=first_pass, windows=[],
        episodes=episodes,
    )

    assert result["selected_code"] == "D.1"
    assert result["usage"] == {"input_tokens": 10}
    assert result["receipts"]["harness"] == "codex"
    assert result["receipts"]["tool_budget_semantics"] == "investigation_calls_v1"
    assert result["receipts"]["total_tool_calls"] == 0
    assert result["receipts"]["budget_exhausted"] is False
    assert len(result["receipts"]["citations"]) == 1


def test_agentic_provider_classifies_without_a_prior_proposal() -> None:
    def runner(**kwargs):
        assert kwargs["mode"] == "classification"
        review = kwargs["review"]
        # A direct classification has no prior proposal to show.
        overview = review.overview()
        assert overview["classification_mode"] == "direct"
        assert "phase_one" not in overview
        assert "first_pass" not in overview["fields"]
        _complete(review, "The cited event supports the classification.")
        return {"session_id": "session", "usage": {"input_tokens": 11}}

    result = _provider(runner).classify(taxonomy=_taxonomy(), incident=INCIDENT, windows=[])

    assert result["selected_code"] == "D.1"
    assert result["receipts"]["mode"] == "classification"
    assert result["usage"] == {"input_tokens": 11}


def test_agentic_provider_sums_counts_and_keeps_full_session_usage() -> None:
    claude_usage = {
        "input_tokens": 3,
        "cache_read_input_tokens": 20,
        "output_tokens": 5,
        "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0},
        "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 7},
        "service_tier": "standard",
        "iterations": [],
    }

    def runner(**kwargs):
        _complete(kwargs["review"], "The cited event supports the classification.")
        return {"session_id": "session", "usage": claude_usage}

    result = _provider(runner).classify(taxonomy=_taxonomy(), incident=INCIDENT, windows=[])

    # The classifier adds the second pass to the first; nested values made that raise TypeError.
    total = Counter(result["usage"])
    total.update(result["usage"])
    assert total == {"input_tokens": 6, "cache_read_input_tokens": 40, "output_tokens": 10}
    assert result["receipts"]["session"]["usage"] == claude_usage


def _trace_review_for_schema_parity() -> TaxonomyEvidenceReview:
    source = {
        "trace": {
            "evidence_scope": {"identity": "evalrdl_tables_v1", "event_lane": ""},
            "execution": {
                "rollout": {"run_id": "run", "task_id": "task", "repeat": 0},
                "events": [
                    {
                        "event_idx": 0,
                        "lane": "",
                        "kind": "message",
                        "role": "assistant",
                        "parts": [{"part_idx": 0, "text": "hello world"}],
                    },
                ],
                "tool_calls": [],
                "attempts": [],
                "artifacts": [],
                "tool_definitions": [],
                "provenance": [],
                "relations": [],
                "prompt_messages": [],
                "prompt_summaries": [],
            },
            "steps": [
                {
                    "step_id": 0,
                    "source": "assistant",
                    "reasoning_content": "thought",
                    "message": "hello world",
                    "tool_calls": [{"name": "run", "arguments": {}}],
                },
                {
                    "step_id": 1,
                    "source": "tool",
                    "observation": "done",
                    "paired_event_idx": 0,
                },
            ],
        }
    }
    return _review(artifact_source=source)


def test_core_read_and_trace_tool_schemas_match_server_validation() -> None:
    review = _trace_review_for_schema_parity()
    specs = {name: (schema, fn) for name, _description, schema, fn in review.specs()}

    # read_evidence / search_evidence / cite_evidence field enum
    expected_fields = list(review.fields)
    read_schema, read_fn = specs["read_evidence"]
    read_props = read_schema["properties"]
    assert read_props["field"] == {"type": "string", "enum": expected_fields}
    assert read_props["offset"] == {"type": "integer", "minimum": 0}
    assert read_props["limit"] == {"type": "integer", "minimum": 1, "maximum": 20_000}
    search_ev_schema, search_ev_fn = specs["search_evidence"]
    cite_ev_schema, cite_ev_fn = specs["cite_evidence"]
    assert search_ev_schema["properties"]["field"] == {"type": "string", "enum": expected_fields}
    assert cite_ev_schema["properties"]["field"] == {"type": "string", "enum": expected_fields}
    for valid_field in expected_fields:
        read_fn(field=valid_field, offset=0, limit=1)
        search_ev_fn(field=valid_field, query="{")
    for invalid_field in ("", "unknown_field"):
        with pytest.raises(ValueError, match="unknown evidence field"):
            read_fn(field=invalid_field)
        with pytest.raises(ValueError, match="unknown evidence field"):
            search_ev_fn(field=invalid_field, query="x")
        with pytest.raises(ValueError, match="unknown evidence field"):
            cite_ev_fn(field=invalid_field, quote="x")
    read_fn(field="incident", offset=read_props["offset"]["minimum"], limit=1)
    with pytest.raises(ValueError, match="offset"):
        read_fn(field="incident", offset=read_props["offset"]["minimum"] - 1)
    read_fn(field="incident", limit=read_props["limit"]["minimum"])
    with pytest.raises(ValueError, match="limit"):
        read_fn(field="incident", limit=read_props["limit"]["minimum"] - 1)
    read_fn(field="incident", limit=read_props["limit"]["maximum"])
    with pytest.raises(ValueError, match="limit"):
        read_fn(field="incident", limit=read_props["limit"]["maximum"] + 1)

    # list_trace_events
    list_schema, list_fn = specs["list_trace_events"]
    list_props = list_schema["properties"]
    assert list_props["offset"] == {"type": "integer", "minimum": 0}
    assert list_props["limit"] == {"type": "integer", "minimum": 1, "maximum": 100}
    assert list_props["lane"] == {"type": ["string", "null"]}
    list_fn(lane=None)
    list_fn(lane="")
    list_fn(offset=list_props["offset"]["minimum"])
    with pytest.raises(ValueError, match="offset"):
        list_fn(offset=list_props["offset"]["minimum"] - 1)
    list_fn(limit=list_props["limit"]["minimum"])
    with pytest.raises(ValueError, match="limit"):
        list_fn(limit=list_props["limit"]["minimum"] - 1)
    list_fn(limit=list_props["limit"]["maximum"])
    with pytest.raises(ValueError, match="limit"):
        list_fn(limit=list_props["limit"]["maximum"] + 1)

    # search_trace
    search_schema, search_fn = specs["search_trace"]
    search_props = search_schema["properties"]
    assert search_props["query"] == {"type": "string", "minLength": 1, "maxLength": 2_000}
    assert search_props["field"] == {
        "type": "string",
        "enum": ["all", "reasoning", "message", "observation", "tool"],
    }
    assert search_props["offset"] == {"type": "integer", "minimum": 0}
    assert search_props["limit"] == {"type": "integer", "minimum": 1, "maximum": 100}
    with pytest.raises(ValueError, match="query"):
        search_fn(query="")
    search_fn(query="a" * search_props["query"]["minLength"])
    search_fn(query="a" * search_props["query"]["maxLength"])
    with pytest.raises(ValueError, match="query"):
        search_fn(query="a" * (search_props["query"]["maxLength"] + 1))
    for allowed_field in search_props["field"]["enum"]:
        search_fn(query="hello", field=allowed_field)
    for rejected_field in ("tool_calls", ""):
        with pytest.raises(ValueError, match="field"):
            search_fn(query="hello", field=rejected_field)
    search_fn(query="hello", offset=search_props["offset"]["minimum"])
    with pytest.raises(ValueError, match="offset"):
        search_fn(query="hello", offset=search_props["offset"]["minimum"] - 1)
    search_fn(query="hello", limit=search_props["limit"]["minimum"])
    with pytest.raises(ValueError, match="limit"):
        search_fn(query="hello", limit=search_props["limit"]["minimum"] - 1)
    search_fn(query="hello", limit=search_props["limit"]["maximum"])
    with pytest.raises(ValueError, match="limit"):
        search_fn(query="hello", limit=search_props["limit"]["maximum"] + 1)

    # read_trace_event_part
    part_schema, part_fn = specs["read_trace_event_part"]
    part_props = part_schema["properties"]
    assert part_props["lane"] == {"type": "string"}
    assert part_props["event_idx"] == {"type": "integer", "minimum": 0}
    assert part_props["part_idx"] == {"type": "integer", "minimum": 0}
    assert part_props["field"] == {"type": "string", "minLength": 1}
    assert part_props["offset"] == {"type": "integer", "minimum": 0}
    assert part_props["limit"] == {"type": "integer", "minimum": 1, "maximum": 20_000}
    part_fn(
        lane="",
        event_idx=part_props["event_idx"]["minimum"],
        part_idx=part_props["part_idx"]["minimum"],
        field="text",
        offset=part_props["offset"]["minimum"],
        limit=part_props["limit"]["minimum"],
    )
    with pytest.raises(ValueError, match="event_idx"):
        part_fn(lane="", event_idx=part_props["event_idx"]["minimum"] - 1, part_idx=0)
    with pytest.raises(ValueError, match="part_idx"):
        part_fn(lane="", event_idx=0, part_idx=part_props["part_idx"]["minimum"] - 1)
    with pytest.raises(ValueError, match="field"):
        part_fn(lane="", event_idx=0, part_idx=0, field="")
    with pytest.raises(ValueError, match="offset"):
        part_fn(lane="", event_idx=0, part_idx=0, offset=part_props["offset"]["minimum"] - 1)
    with pytest.raises(ValueError, match="limit"):
        part_fn(lane="", event_idx=0, part_idx=0, limit=part_props["limit"]["minimum"] - 1)
    part_fn(lane="", event_idx=0, part_idx=0, limit=part_props["limit"]["maximum"])
    with pytest.raises(ValueError, match="limit"):
        part_fn(lane="", event_idx=0, part_idx=0, limit=part_props["limit"]["maximum"] + 1)


def test_evidence_field_enum_tracks_configured_review_fields() -> None:
    review = TaxonomyEvidenceReview(
        taxonomy=_taxonomy(),
        incident={"id": "r1", "text": "example"},
        first_pass=None,
        episodes=[],
        windows=[{"window": 0, "text": "slice 0"}],
    )
    specs = {name: schema for name, _description, schema, _fn in review.specs()}
    expected = ["incident", "episodes", "window:0"]
    assert list(review.fields) == expected
    for tool_name in ("read_evidence", "search_evidence", "cite_evidence"):
        assert specs[tool_name]["properties"]["field"] == {"type": "string", "enum": expected}
