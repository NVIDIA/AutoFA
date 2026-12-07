# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Append-only records for independent detector observations."""

from __future__ import annotations

import fcntl
import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RECORD_KIND = "detector_observation"
log = logging.getLogger(__name__)


@contextmanager
def detection_output_lock(path: str | Path) -> Iterator[None]:
    """Hold exclusive ownership of one detector journal across resume and append."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.with_name(f"{destination.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@dataclass(frozen=True)
class DetectionIdentity:
    """Content identity of one completed rollout and detector judgment."""

    rollout_id: str
    rubric_sha256: str
    incident_sha256: str
    evidence_sha256: str
    taxonomy_sha256: str | None
    judge_configuration_sha256: str
    window_budget: int | None = None


def window_budget_identity(digest_budget: Any) -> int | None:
    """Return the window budget that shaped the judged evidence, or None when unwindowed."""
    if not isinstance(digest_budget, dict) or not digest_budget.get("requires_windowing"):
        return None
    target = digest_budget.get("target_serialized_characters")
    return target if type(target) is int else None


def record_window_budget(record: dict[str, Any]) -> int | None:
    """Return the detector-scoped window budget, with legacy digest fallback."""
    if "window_budget" in record:
        budget = record.get("window_budget")
        return budget if type(budget) is int else None
    return window_budget_identity(record.get("digest_budget"))


def completed_detection_identities(
    records: Sequence[dict[str, Any]],
) -> frozenset[DetectionIdentity]:
    """Index exact completed judgments from the latest record for each measurement identity."""
    latest: dict[DetectionIdentity, dict[str, Any]] = {}
    for record in records:
        identity = _record_identity(record)
        if identity is not None:
            latest[identity] = record

    identities: set[DetectionIdentity] = set()
    for identity, record in latest.items():
        if record.get("status") == "ok":
            identities.add(identity)
    return frozenset(identities)


def _record_identity(record: dict[str, Any]) -> DetectionIdentity | None:
    source = record.get("source") or {}
    rubric = record.get("rubric") or {}
    taxonomy = record.get("taxonomy")
    judge = record.get("judge") or {}
    rollout_id = source.get("rollout_id")
    rubric_sha256 = rubric.get("sha256")
    incident_sha256 = record.get("incident_sha256")
    evidence_sha256 = record.get("evidence_sha256")
    judge_sha256 = judge.get("configuration_sha256")
    taxonomy_sha256 = taxonomy.get("sha256") if isinstance(taxonomy, dict) else None
    if not (
        isinstance(rollout_id, str)
        and rollout_id
        and isinstance(rubric_sha256, str)
        and rubric_sha256
        and isinstance(incident_sha256, str)
        and incident_sha256
        and isinstance(evidence_sha256, str)
        and evidence_sha256
        and isinstance(judge_sha256, str)
        and judge_sha256
        and (taxonomy_sha256 is None or isinstance(taxonomy_sha256, str))
    ):
        return None
    return DetectionIdentity(
        rollout_id=rollout_id,
        rubric_sha256=rubric_sha256,
        incident_sha256=incident_sha256,
        evidence_sha256=evidence_sha256,
        taxonomy_sha256=taxonomy_sha256,
        judge_configuration_sha256=judge_sha256,
        window_budget=record_window_budget(record),
    )


def detection_record(
    *,
    status: str,
    analysis: dict[str, Any] | None,
    rollout_id: str,
    run_id: str,
    task_id: str,
    repeat: int,
    lane: str | None,
    benchmark: str | None,
    model: str | None,
    agent_ref: str | None,
    reward: float | None,
    judge: dict[str, Any],
    digest_budget: dict[str, Any] | None,
    window_budget: int | None,
    evidence_receipt: dict[str, Any] | None,
    detection_latency_ms: int | None,
    selection: dict[str, Any],
    judge_attempted: bool,
    evaluation_outcome: str = "unknown",
    error_type: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Return one stable record for a rollout and one leaf detector."""
    analysis = analysis or {}
    outcome = (
        "unscored"
        if reward is None
        else "positive_reward"
        if reward > 0
        else "zero_reward"
        if reward == 0
        else "negative_reward"
    )
    taxonomy = (
        {
            "id": analysis.get("taxonomy_id"),
            "name": analysis.get("taxonomy_name"),
            "version": analysis.get("taxonomy_version"),
            "sha256": analysis.get("taxonomy_sha256"),
        }
        if analysis.get("taxonomy_sha256") is not None
        else None
    )
    return {
        "kind": RECORD_KIND,
        "schema_version": 1,
        "status": status,
        "source": {
            "rollout_id": rollout_id,
            "run_id": run_id,
            "task_id": task_id,
            "repeat": repeat,
            "lane": lane,
            "benchmark": benchmark,
            "model": model,
            "agent_ref": agent_ref,
            "reward": reward,
            "outcome": outcome,
            "evaluation_outcome": evaluation_outcome,
        },
        "taxonomy": taxonomy,
        "incident_id": analysis.get("incident_id"),
        "incident_sha256": analysis.get("incident_sha256"),
        "evidence_sha256": analysis.get("evidence_sha256"),
        "rubric": analysis.get("rubric") or {},
        "verdict": analysis.get("verdict"),
        "rationale": analysis.get("rationale"),
        "evidence_support": analysis.get("evidence_support"),
        "citations": list(analysis.get("citations") or []),
        "first_pass": analysis.get("first_pass") or {},
        "second_pass": analysis.get("second_pass") or {},
        "windowed": bool(analysis.get("windowed")),
        "window_count": int(analysis.get("window_count") or 1),
        "window_receipts": list(analysis.get("window_receipts") or []),
        "asset_evidence": list(analysis.get("asset_evidence") or []),
        "criteria": list(analysis.get("criteria") or []),
        "candidates": list(analysis.get("candidates") or []),
        "observed_subtype_ids": list(analysis.get("observed_subtype_ids") or []),
        "reconciliation": analysis.get("reconciliation") or {},
        "review_status": analysis.get("review_status") or "screened_only",
        "judge": {
            **judge,
            "model": analysis.get("model") or judge.get("requested_model"),
            "attempted": judge_attempted,
        },
        "selection": dict(selection),
        "digest_budget": digest_budget,
        "window_budget": window_budget,
        "evidence_receipt": evidence_receipt or {},
        "detection_latency_ms": detection_latency_ms,
        "provider_calls": int(analysis.get("provider_calls") or 0),
        "usage": analysis.get("usage") or {},
        "error_type": error_type,
        "error": error,
    }


def append_detection(path: str | Path, record: dict[str, Any]) -> None:
    """Append one complete JSON record, repairing a missing delimiter."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    needs_delimiter = destination.is_file() and destination.stat().st_size > 0
    if needs_delimiter:
        with destination.open("rb") as handle:
            handle.seek(-1, 2)
            needs_delimiter = handle.read(1) not in (b"\n", b"\r")
    with destination.open("a", encoding="utf-8") as handle:
        if needs_delimiter:
            handle.write("\n")
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def read_detections(
    path: str | Path,
    *,
    tolerate_truncated_final: bool = False,
    repair_truncated_final: bool = False,
) -> list[dict[str, Any]]:
    """Read detection records and optionally ignore or repair a truncated final line."""
    source = Path(path)
    if not source.exists():
        return []
    if repair_truncated_final and not tolerate_truncated_final:
        raise ValueError("repair_truncated_final requires tolerate_truncated_final")
    data = source.read_bytes()
    lines = data.splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    offset = 0
    for line_number, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            offset += len(raw_line)
            continue
        try:
            record = json.loads(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            truncated = (
                tolerate_truncated_final
                and line_number == len(lines)
                and not raw_line.endswith((b"\n", b"\r"))
            )
            if not truncated:
                detail = exc.msg if isinstance(exc, json.JSONDecodeError) else str(exc)
                raise ValueError(f"{source}:{line_number}: malformed JSON: {detail}") from exc
            log.warning("ignoring truncated final JSONL line %s:%d", source, line_number)
            if repair_truncated_final:
                with source.open("r+b") as handle:
                    handle.truncate(offset)
            break
        if not isinstance(record, dict) or record.get("kind") != RECORD_KIND:
            raise ValueError(f"{source}:{line_number}: not a detector observation record")
        rows.append(record)
        offset += len(raw_line)
    return rows


def latest_detections(path: str | Path) -> list[dict[str, Any]]:
    """Return the last record for each complete rollout measurement identity."""
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for record in read_detections(path):
        latest[_measurement_key(record)] = record
    return list(latest.values())


def summarize_detections(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return descriptive eligible-denominator counts without prevalence claims."""
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index, record in enumerate(records):
        key = _measurement_key(record)
        latest[key if key[0] else (*key, "unidentified", index)] = record
    counters: dict[tuple[Any, ...], dict[str, Any]] = {}
    for record in latest.values():
        rubric = record.get("rubric") or {}
        source = record.get("source") or {}
        judge = record.get("judge") or {}
        key = (
            str(rubric.get("id") or rubric.get("leaf_code") or "unknown"),
            str(rubric.get("version") or "unknown"),
            str(rubric.get("sha256") or "unknown"),
            str(judge.get("evidence_scope") or rubric.get("evidence_scope") or "unknown"),
            str(judge.get("configuration_sha256") or "unknown"),
            record_window_budget(record) or -1,
            str(source.get("evaluation_outcome") or "unknown"),
            str(record.get("review_status") or "screened_only"),
        )
        summary = counters.setdefault(
            key,
            {
                "rubric_id": key[0],
                "rubric_version": key[1],
                "rubric_sha256": key[2],
                "evidence_scope": key[3],
                "judge_configuration_sha256": key[4],
                "window_budget": None if key[5] == -1 else key[5],
                "evaluation_outcome": key[6],
                "review_status": key[7],
                "eligible": 0,
                "observed": 0,
                "not_observed": 0,
                "insufficient_evidence": 0,
                "error": 0,
            },
        )
        summary["eligible"] += 1
        verdict = record.get("verdict")
        if record.get("status") == "ok" and verdict in {
            "observed",
            "not_observed",
            "insufficient_evidence",
        }:
            summary[str(verdict)] += 1
        else:
            summary["error"] += 1
    return [counters[key] for key in sorted(counters)]


def _measurement_key(record: dict[str, Any]) -> tuple[Any, ...]:
    source = record.get("source") or {}
    rubric = record.get("rubric") or {}
    taxonomy = record.get("taxonomy") or {}
    judge = record.get("judge") or {}
    return (
        str(source.get("rollout_id") or ""),
        str(rubric.get("sha256") or rubric.get("leaf_code") or ""),
        str(record.get("evidence_sha256") or record.get("incident_sha256") or ""),
        str(taxonomy.get("sha256") or ""),
        str(judge.get("configuration_sha256") or ""),
        record_window_budget(record) or -1,
    )
