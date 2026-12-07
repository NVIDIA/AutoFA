# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run detectors over evidence prepared by AutoFA's rollout pipeline."""

from __future__ import annotations

import time
from typing import Any

from autofa.taxonomy.classifier import incident_identity
from autofa.taxonomy.pipeline import evidence_quality_report
from autofa.taxonomy.trace_windows import TraceWindowingError

from .agentic import AgenticDetector
from .detector import Detector, DetectorReviewError
from .evidence import DetectorEvidenceView, project_detector_evidence


def detect_prepared(
    detector: Detector | AgenticDetector, prepared: dict[str, Any]
) -> dict[str, Any]:
    """Run one detector over a prepared evidence record."""
    incident = detector_incident(detector, prepared)
    provenance = incident.get("source_provenance") if isinstance(incident, dict) else {}
    provenance = provenance if isinstance(provenance, dict) else {}
    row = {
        key: prepared.get(key)
        for key in (
            "rollout_id",
            "run_id",
            "task_id",
            "repeat",
            "lane",
            "benchmark",
            "model",
            "agent_ref",
            "evaluation_outcome",
            "digest_budget",
            "evidence_receipt",
            "evidence_quality",
        )
    }
    row["reward"] = provenance.get("reward", prepared.get("reward"))
    row["rubric"] = detector.rubric.to_dict()
    row["judge_attempted"] = False
    quality = prepared.get("evidence_quality") or (
        evidence_quality_report(incident) if isinstance(incident, dict) else None
    )
    row["evidence_quality"] = quality
    if quality and quality.get("status") == "fail":
        return {
            **row,
            "status": "needs_evidence",
            "error_type": "EvidenceQualityError",
            "error": "; ".join(issue["detail"] for issue in quality.get("issues") or []),
        }
    recovering_windowing = _can_recover_trace_only_windowing(detector, prepared)
    if prepared.get("status") != "prepared" and not recovering_windowing:
        return {
            **row,
            "status": str(prepared.get("status") or "error"),
            "error_type": prepared.get("error_type"),
            "error": prepared.get("error") or "prepared evidence is unavailable",
        }
    try:
        source_incident, scoped = _resolve_evidence_view(detector, prepared)
        incident_id, incident_sha256 = incident_identity(scoped.incident)
    except TraceWindowingError as exc:
        if recovering_windowing:
            return {
                **row,
                "status": "needs_windowing",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        return {
            **row,
            "status": "error",
            "analysis": {"rubric": detector.rubric.to_dict()},
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    except Exception as exc:  # noqa: BLE001 - one invalid evidence view must not abort the batch
        return {
            **row,
            "status": "error",
            "analysis": {"rubric": detector.rubric.to_dict()},
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    identity_analysis = {
        "incident_id": incident_id,
        "incident_sha256": incident_sha256,
        "evidence_sha256": scoped.sha256,
        "rubric": detector.rubric.to_dict(),
        "windowed": bool(scoped.windows),
        "window_count": len(scoped.windows) if scoped.windows else 1,
    }
    try:
        started = time.perf_counter()
        row["judge_attempted"] = True
        max_characters = prepared.get("max_serialized_characters")
        detect_kwargs = {
            "windows": prepared.get("windows") or [],
            "artifact_source": prepared.get("artifact_source"),
            "max_serialized_characters": (
                max_characters if type(max_characters) is int else None
            ),
        }
        result = detector.detect(source_incident, **detect_kwargs)
        row["analysis"] = result.to_dict()
        row["detection_latency_ms"] = round((time.perf_counter() - started) * 1000)
    except Exception as exc:  # noqa: BLE001 - one detector must not abort the batch
        cause = exc.__cause__ if isinstance(exc, DetectorReviewError) else None
        error_analysis: dict[str, Any] = (
            exc.analysis
            if isinstance(exc, DetectorReviewError)
            else {
                **(
                    {"provider_calls": int(getattr(exc, "provider_calls", 0) or 0)}
                    if getattr(exc, "provider_calls", None)
                    else {}
                ),
                **(
                    {"usage": dict(getattr(exc, "usage", {}) or {})}
                    if getattr(exc, "usage", None)
                    else {}
                ),
                **(
                    {"asset_evidence": list(getattr(exc, "asset_evidence", []) or [])}
                    if getattr(exc, "asset_evidence", None)
                    else {}
                ),
            }
        )
        return {
            **row,
            "status": "error",
            "analysis": {
                **identity_analysis,
                **error_analysis,
            },
            "error_type": type(cause or exc).__name__,
            "error": str(exc),
        }
    row["status"] = "ok"
    return row


def can_detect_prepared(
    detector: Detector | AgenticDetector,
    prepared: dict[str, Any],
) -> bool:
    """Return whether prepared evidence can be projected for this detector."""
    return prepared.get("status") == "prepared" or _can_recover_trace_only_windowing(
        detector, prepared
    )


def _can_recover_trace_only_windowing(
    detector: Detector | AgenticDetector,
    prepared: dict[str, Any],
) -> bool:
    return (
        prepared.get("status") == "needs_windowing"
        and detector.rubric.evidence_scope == "trace_only"
        and isinstance(prepared.get("trace_only_incident_source"), dict)
    )


def detector_incident(
    detector: Detector | AgenticDetector,
    prepared: dict[str, Any],
) -> Any:
    """Return the uncompacted source for trace-only projection when available."""
    if detector.rubric.evidence_scope == "trace_only":
        source = prepared.get("trace_only_incident_source")
        if isinstance(source, dict):
            return source
    return prepared.get("incident")


def _resolve_evidence_view(
    detector: Detector | AgenticDetector,
    prepared: dict[str, Any],
) -> tuple[dict[str, Any], DetectorEvidenceView]:
    incident = detector_incident(detector, prepared)
    if not isinstance(incident, dict):
        raise ValueError("prepared detector incident is unavailable")
    max_characters = prepared.get("max_serialized_characters")
    try:
        return incident, project_detector_evidence(
            incident,
            prepared.get("windows") or [],
            prepared.get("artifact_source"),
            scope=detector.rubric.evidence_scope,
            max_serialized_characters=(
                max_characters if type(max_characters) is int else None
            ),
        )
    except TraceWindowingError:
        fallback = prepared.get("incident")
        if (
            detector.rubric.evidence_scope != "trace_only"
            or not isinstance(fallback, dict)
            or fallback is incident
        ):
            raise
        return fallback, project_detector_evidence(
            fallback,
            prepared.get("windows") or [],
            prepared.get("artifact_source"),
            scope="trace_only",
            max_serialized_characters=(
                max_characters if type(max_characters) is int else None
            ),
        )


def detector_evidence_view(
    detector: Detector | AgenticDetector,
    prepared: dict[str, Any],
) -> DetectorEvidenceView:
    """Return exactly the scope-projected evidence this detector will judge."""
    return _resolve_evidence_view(detector, prepared)[1]
