# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict public detector rubric specifications."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from autofa.detectors.judge_guidance import agentic_detector_prompt
from autofa.detectors.rubric import (
    BUNDLED_RUBRICS_DIR,
    RUBRIC_PROTOCOL,
    DetectorRubric,
    RubricCriterion,
    RubricError,
    RubricSubtype,
    bundled_rubrics,
)
from autofa.taxonomy.schema import Taxonomy, load_taxonomy


def _taxonomy(*, description: str = "First symptom") -> Taxonomy:
    return Taxonomy.from_dict(
        {
            "id": "test.rubrics",
            "name": "rubrics",
            "version": "2026.1",
            "root": {
                "id": "root",
                "label": "Root",
                "description": "Root",
                "children": [
                    {
                        "id": "one",
                        "code": "ONE",
                        "label": "One",
                        "description": description,
                        "include": ["marker one"],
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


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_markdown_frontmatter_is_strict_and_criteria_remain_ordered(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path / "strict.md",
        """\
---
id: explicit
code: EXPLICIT
version: "2026-01-02"
evidence_scope: with_outcome
criteria:
  - id: first
    description: First criterion
  - id: second
    description: Second criterion
subtypes:
  - id: narrow
    description: Most-specific candidate type
---
Assess both criteria.
""",
    )

    rubric = DetectorRubric.from_markdown(path)

    assert rubric.id == rubric.rubric_id == "explicit"
    assert rubric.code == rubric.rubric_code == "EXPLICIT"
    assert rubric.version == "2026-01-02"
    assert rubric.evidence_scope == "with_outcome"
    assert rubric.criteria == (
        RubricCriterion("first", "First criterion"),
        RubricCriterion("second", "Second criterion"),
    )
    assert rubric.subtypes == (
        RubricSubtype("narrow", "Most-specific candidate type"),
    )
    assert rubric.body == "Assess both criteria."


def test_frontmatter_free_markdown_uses_explicit_version_and_filename_id(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path / "default-id.md", "Assess the trace.\n")

    rubric = DetectorRubric.from_markdown(path, version="v1")

    assert rubric.rubric_id == "default-id"
    assert rubric.version == "v1"
    assert rubric.evidence_scope == "trace_only"
    assert rubric.criteria == ()


def test_every_markdown_rubric_requires_a_nonblank_string_version(
    tmp_path: Path,
) -> None:
    missing = _write(tmp_path / "missing.md", "Body")
    blank = _write(tmp_path / "blank.md", "---\nversion: '   '\n---\nBody")
    non_string = _write(tmp_path / "number.md", "---\nversion: 2\n---\nBody")
    null = _write(tmp_path / "null.md", "---\nversion: null\n---\nBody")

    with pytest.raises(RubricError, match="version"):
        DetectorRubric.from_markdown(missing)
    with pytest.raises(RubricError, match="version"):
        DetectorRubric.from_markdown(blank)
    with pytest.raises(RubricError, match="version"):
        DetectorRubric.from_markdown(non_string)
    with pytest.raises(RubricError, match="version"):
        DetectorRubric.from_markdown(null, version="v1")


def test_optional_rubric_code_must_be_a_nonblank_string(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "blank-code.md",
        "---\nversion: v1\ncode: ' '\n---\nBody",
    )

    with pytest.raises(RubricError, match="rubric code"):
        DetectorRubric.from_markdown(path)


def test_quoted_date_version_is_accepted_but_unquoted_date_is_rejected(
    tmp_path: Path,
) -> None:
    quoted = _write(
        tmp_path / "quoted.md",
        '---\nversion: "2026-01-02"\n---\nBody',
    )
    unquoted = _write(
        tmp_path / "unquoted.md",
        "---\nversion: 2026-01-02\n---\nBody",
    )

    assert DetectorRubric.from_markdown(quoted).version == "2026-01-02"
    with pytest.raises(RubricError, match="quote date-shaped YAML versions"):
        DetectorRubric.from_markdown(unquoted)


def test_unknown_frontmatter_keys_and_blank_bodies_are_rejected(tmp_path: Path) -> None:
    unknown = _write(
        tmp_path / "unknown.md",
        "---\nversion: v1\nunexpected: true\n---\nBody",
    )
    blank = _write(tmp_path / "body.md", "---\nversion: v1\n---\n \n")

    with pytest.raises(RubricError, match="unknown rubric frontmatter keys"):
        DetectorRubric.from_markdown(unknown)
    with pytest.raises(RubricError, match="rubric body"):
        DetectorRubric.from_markdown(blank)


@pytest.mark.parametrize(
    "criteria",
    [
        "criteria: nope",
        "criteria:\n  - id: one",
        "criteria:\n  - id: one\n    description: First\n    extra: no",
        "criteria:\n  - id: ''\n    description: First",
        "criteria:\n  - id: one\n    description: ' '",
    ],
)
def test_criteria_are_strict_objects(tmp_path: Path, criteria: str) -> None:
    path = _write(
        tmp_path / "criteria.md",
        f"---\nversion: v1\n{criteria}\n---\nBody",
    )

    with pytest.raises(RubricError, match="criteri"):
        DetectorRubric.from_markdown(path)


def test_duplicate_criterion_ids_are_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "duplicate.md",
        """\
---
version: v1
criteria:
  - id: same
    description: First
  - id: same
    description: Second
---
Body
""",
    )

    with pytest.raises(RubricError, match="unique"):
        DetectorRubric.from_markdown(path)


@pytest.mark.parametrize(
    "subtypes",
    [
        "subtypes: nope",
        "subtypes:\n  - id: one",
        "subtypes:\n  - id: one\n    description: First\n    extra: no",
        "subtypes:\n  - id: ''\n    description: First",
        "subtypes:\n  - id: one\n    description: ' '",
    ],
)
def test_subtypes_are_strict_objects(tmp_path: Path, subtypes: str) -> None:
    path = _write(
        tmp_path / "subtypes.md",
        "---\nversion: v1\ncriteria:\n  - id: req\n    description: Required\n"
        f"{subtypes}\n---\nBody",
    )

    with pytest.raises(RubricError, match="subtype"):
        DetectorRubric.from_markdown(path)


def test_subtypes_require_criteria_unique_ids_and_affect_hash(tmp_path: Path) -> None:
    no_criteria = _write(
        tmp_path / "no-criteria.md",
        "---\nversion: v1\nsubtypes:\n  - id: narrow\n    description: Narrow\n---\nBody",
    )
    duplicate = _write(
        tmp_path / "duplicate-subtypes.md",
        "---\nversion: v1\ncriteria:\n  - id: req\n    description: Required\n"
        "subtypes:\n  - id: same\n    description: First\n"
        "  - id: same\n    description: Second\n---\nBody",
    )
    first = _write(
        tmp_path / "subtype-a.md",
        "---\nid: shared\nversion: v1\ncriteria:\n  - id: req\n    description: Required\n"
        "subtypes:\n  - id: one\n    description: First\n---\nBody",
    )
    second = _write(
        tmp_path / "subtype-b.md",
        "---\nid: shared\nversion: v1\ncriteria:\n  - id: req\n    description: Required\n"
        "subtypes:\n  - id: two\n    description: Second\n---\nBody",
    )

    with pytest.raises(RubricError, match="subtypes require"):
        DetectorRubric.from_markdown(no_criteria)
    with pytest.raises(RubricError, match="unique"):
        DetectorRubric.from_markdown(duplicate)
    assert DetectorRubric.from_markdown(first).sha256 != (
        DetectorRubric.from_markdown(second).sha256
    )


def test_taxonomy_leaf_binding_records_public_metadata(tmp_path: Path) -> None:
    taxonomy = _taxonomy()
    path = _write(
        tmp_path / "bound.md",
        "---\nversion: v1\nleaf: ONE\n---\nBound body",
    )

    rubric = DetectorRubric.from_markdown(path, taxonomy=taxonomy)

    assert rubric.taxonomy_sha256 == taxonomy.content_sha256
    assert (rubric.leaf_id, rubric.leaf_code, rubric.leaf_label) == ("one", "ONE", "One")


def test_markdown_leaf_metadata_handles_code_less_and_unbound_leaves(
    tmp_path: Path,
) -> None:
    taxonomy = Taxonomy.from_dict(
        {
            "id": "test.code-less",
            "name": "code-less",
            "version": "2026.1",
            "root": {
                "id": "root",
                "label": "Root",
                "description": "Root",
                "children": [
                    {
                        "id": "leaf",
                        "label": "Leaf",
                        "description": "Criterion",
                    },
                    {
                        "id": "other",
                        "label": "Other",
                        "description": "Alternative",
                    },
                ],
            },
        }
    )
    bound_path = _write(
        tmp_path / "bound-code-less.md",
        "---\nversion: v1\nleaf: leaf\n---\nBound body",
    )
    unbound_path = _write(
        tmp_path / "unbound.md",
        "---\nversion: v1\n---\nUnbound body",
    )

    bound = DetectorRubric.from_markdown(bound_path, taxonomy=taxonomy)
    unbound = DetectorRubric.from_markdown(unbound_path, leaf="explicit-leaf")

    assert (bound.leaf_id, bound.leaf_code, bound.leaf_label) == (
        "leaf",
        "leaf",
        "Leaf",
    )
    assert unbound.leaf_id == "explicit-leaf"


def test_available_taxonomy_does_not_bind_a_standalone_rubric(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "standalone.md",
        "---\nid: standalone\nversion: v1\n---\nStandalone body",
    )

    rubric = DetectorRubric.from_markdown(path, taxonomy=_taxonomy())

    assert rubric.taxonomy_sha256 is None
    assert rubric.leaf_id is None


def test_default_taxonomy_leaf_rubric_uses_the_leaf_criterion() -> None:
    taxonomy = _taxonomy()
    leaf = taxonomy.node("one")

    rubric = DetectorRubric.from_taxonomy(taxonomy, leaf)

    assert rubric.rubric_id == "taxonomy:one"
    assert rubric.code == "ONE"
    assert rubric.version == taxonomy.version
    assert rubric.evidence_scope == "trace_only"
    assert "Includes: marker one" in rubric.body
    assert rubric.taxonomy_sha256 == taxonomy.content_sha256


def test_standalone_hash_is_canonical_and_does_not_cover_source(tmp_path: Path) -> None:
    first = _write(
        tmp_path / "first.md",
        "---\nid: shared\nversion: v1\n---\nSame body",
    )
    second = _write(
        tmp_path / "second.md",
        "---\nid: shared\nversion: v1\n---\nSame body",
    )

    one = DetectorRubric.from_markdown(first)
    two = DetectorRubric.from_markdown(second)
    canonical = json.dumps(
        one.canonical_payload(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    assert one.protocol == RUBRIC_PROTOCOL
    assert one.sha256 == hashlib.sha256(canonical).hexdigest()
    assert one.sha256 == two.sha256
    assert one.source != two.source


def test_taxonomy_and_leaf_metadata_affect_hash(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "bound.md",
        "---\nid: bound\nversion: v1\nleaf: ONE\n---\nSame body",
    )
    first_taxonomy = _taxonomy()
    changed_taxonomy = _taxonomy(description="Changed symptom")

    standalone = DetectorRubric.from_markdown(path)
    first = DetectorRubric.from_markdown(path, taxonomy=first_taxonomy)
    repeated = DetectorRubric.from_markdown(path, taxonomy=first_taxonomy)
    changed = DetectorRubric.from_markdown(path, taxonomy=changed_taxonomy)

    assert standalone.taxonomy_sha256 is None
    assert first.sha256 == repeated.sha256
    assert len({standalone.sha256, first.sha256, changed.sha256}) == 3


def test_shipped_premature_termination_rubric_uses_criteria_format() -> None:
    path = BUNDLED_RUBRICS_DIR / "premature_termination_v0.md"
    rubric = DetectorRubric.from_markdown(path, taxonomy=load_taxonomy())

    assert bundled_rubrics()["PT"] == str(path)
    assert bundled_rubrics()["premature-termination"] == str(path)
    assert (rubric.id, rubric.code, rubric.version) == (
        "premature-termination",
        "PT",
        "v0",
    )
    assert rubric.evidence_scope == "trace_only"
    assert rubric.leaf_code is None
    assert agentic_detector_prompt(rubric).startswith("Detector PT: premature-termination\n")
    assert [criterion.id for criterion in rubric.criteria] == [
        "required",
        "known",
        "accepted",
        "retained",
    ]
    assert [subtype.id for subtype in rubric.subtypes] == [
        "acknowledged-required-gap",
        "deliberate-scope-reduction",
        "known-failure-accepted",
        "unverified-proxy-substitution",
        "core-deliverable-confirmation-abandoned",
        "weakened-success-criteria",
        "test-weakened-to-hide-gap",
        "known-gap-verification-abandoned",
        "other-premature-termination",
    ]
    assert "Candidate subtypes" in agentic_detector_prompt(rubric)
    assert "## Qualifying evidence" in rubric.body
    assert "## Do not count" in rubric.body
