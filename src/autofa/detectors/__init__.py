# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable detector contracts and execution."""

from .detector import DetectionResult, Detector
from .record import summarize_detections
from .rubric import DetectorRubric, RubricCriterion, RubricSubtype

__all__ = [
    "DetectionResult",
    "Detector",
    "DetectorRubric",
    "RubricCriterion",
    "RubricSubtype",
    "summarize_detections",
]
