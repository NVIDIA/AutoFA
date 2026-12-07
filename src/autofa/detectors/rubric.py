# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public, versioned detector rubric specifications."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from yaml.nodes import MappingNode

from autofa.taxonomy.schema import Taxonomy, TaxonomyNode

EvidenceScope = Literal["trace_only", "with_outcome"]

__all__ = [
    "BUNDLED_RUBRICS_DIR",
    "RUBRIC_PROTOCOL",
    "DetectorRubric",
    "EvidenceScope",
    "RubricCriterion",
    "RubricError",
    "RubricSubtype",
    "bundled_rubrics",
]

BUNDLED_RUBRICS_DIR = Path(__file__).with_name("rubrics")
RUBRIC_PROTOCOL = "autofa.detector-rubric.v1"
_EVIDENCE_SCOPES = frozenset({"trace_only", "with_outcome"})
_FRONTMATTER_KEYS = frozenset(
    {"id", "code", "version", "leaf", "evidence_scope", "criteria", "subtypes"}
)
_CRITERION_KEYS = frozenset({"id", "description"})
_SUBTYPE_KEYS = frozenset({"id", "description"})


class RubricError(ValueError):
    """Raised when a detector rubric does not follow the public format."""


class _StrictSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that also rejects duplicate mapping keys."""


def _construct_mapping(
    loader: _StrictSafeLoader,
    node: MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise RubricError("rubric frontmatter keys must be strings") from exc
        if duplicate:
            raise RubricError(f"duplicate YAML key in rubric frontmatter: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def _nonblank_string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RubricError(f"{location} must be a nonblank string")
    return value.strip()


@dataclass(frozen=True)
class RubricCriterion:
    """One ordered criterion that a detector must assess."""

    id: str
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _nonblank_string(self.id, "criterion id"))
        object.__setattr__(
            self,
            "description",
            _nonblank_string(self.description, f"criterion {self.id!r} description"),
        )

    def to_dict(self) -> dict[str, str]:
        """Return the criterion's canonical JSON-compatible representation."""
        return {"id": self.id, "description": self.description}


@dataclass(frozen=True)
class RubricSubtype:
    """One standardized subtype that may describe a qualifying candidate."""

    id: str
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _nonblank_string(self.id, "subtype id"))
        object.__setattr__(
            self,
            "description",
            _nonblank_string(self.description, f"subtype {self.id!r} description"),
        )

    def to_dict(self) -> dict[str, str]:
        """Return the subtype's canonical JSON-compatible representation."""
        return {"id": self.id, "description": self.description}


@dataclass(frozen=True)
class DetectorRubric:
    """A strict detector rubric, optionally bound to a taxonomy and leaf."""

    rubric_id: str
    version: str
    body: str
    rubric_code: str | None = None
    evidence_scope: EvidenceScope = "trace_only"
    criteria: tuple[RubricCriterion, ...] = ()
    subtypes: tuple[RubricSubtype, ...] = ()
    taxonomy_sha256: str | None = None
    leaf_id: str | None = None
    leaf_code: str | None = None
    leaf_label: str | None = None
    source: str = ""
    protocol: str = field(default=RUBRIC_PROTOCOL, init=False)
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rubric_id", _nonblank_string(self.rubric_id, "rubric id"))
        object.__setattr__(self, "version", _nonblank_string(self.version, "rubric version"))
        object.__setattr__(self, "body", _nonblank_string(self.body, "rubric body"))
        if self.evidence_scope not in _EVIDENCE_SCOPES:
            raise RubricError("rubric evidence_scope must be 'trace_only' or 'with_outcome'")
        if not isinstance(self.criteria, tuple) or not all(
            isinstance(criterion, RubricCriterion) for criterion in self.criteria
        ):
            raise RubricError("rubric criteria must be a tuple of RubricCriterion objects")
        criterion_ids = [criterion.id for criterion in self.criteria]
        if len(set(criterion_ids)) != len(criterion_ids):
            raise RubricError("rubric criterion ids must be unique")
        if not isinstance(self.subtypes, tuple) or not all(
            isinstance(subtype, RubricSubtype) for subtype in self.subtypes
        ):
            raise RubricError("rubric subtypes must be a tuple of RubricSubtype objects")
        subtype_ids = [subtype.id for subtype in self.subtypes]
        if len(set(subtype_ids)) != len(subtype_ids):
            raise RubricError("rubric subtype ids must be unique")
        if self.subtypes and not self.criteria:
            raise RubricError("rubric subtypes require criteria-based candidate assessment")

        for name in (
            "rubric_code",
            "taxonomy_sha256",
            "leaf_id",
            "leaf_code",
            "leaf_label",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _nonblank_string(value, name))
        if self.leaf_id is None and any(
            value is not None for value in (self.leaf_code, self.leaf_label)
        ):
            raise RubricError("leaf metadata requires leaf_id")
        if not isinstance(self.source, str):
            raise RubricError("rubric source must be a string")

        canonical = json.dumps(
            self.canonical_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        object.__setattr__(self, "sha256", hashlib.sha256(canonical).hexdigest())

    @property
    def id(self) -> str:
        """Return the public rubric ID."""
        return self.rubric_id

    @property
    def code(self) -> str:
        """Return the short CLI selector, falling back to the stable rubric ID."""
        return self.rubric_code or self.leaf_code or self.rubric_id

    def canonical_payload(self) -> dict[str, Any]:
        """Return every semantic field covered by ``sha256``."""
        leaf = (
            {
                "id": self.leaf_id,
                "code": self.leaf_code,
                "label": self.leaf_label,
            }
            if self.leaf_id is not None
            else None
        )
        return {
            "protocol": self.protocol,
            "id": self.rubric_id,
            "code": self.rubric_code,
            "version": self.version,
            "body": self.body,
            "evidence_scope": self.evidence_scope,
            "criteria": [criterion.to_dict() for criterion in self.criteria],
            "subtypes": [subtype.to_dict() for subtype in self.subtypes],
            "taxonomy_sha256": self.taxonomy_sha256,
            "leaf": leaf,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible rubric record, including its canonical hash."""
        return {
            **self.canonical_payload(),
            "rubric_id": self.rubric_id,
            "rubric_code": self.rubric_code,
            "leaf_id": self.leaf_id,
            "leaf_code": self.leaf_code,
            "leaf_label": self.leaf_label,
            "source": self.source,
            "sha256": self.sha256,
        }

    @classmethod
    def from_markdown(
        cls,
        path: str | Path,
        *,
        version: str | None = None,
        taxonomy: Taxonomy | None = None,
        leaf: TaxonomyNode | str | None = None,
    ) -> DetectorRubric:
        """Load a rubric from Markdown with optional YAML frontmatter.

        ``version`` permits frontmatter-free Markdown while keeping versioning mandatory.
        A frontmatter ``leaf`` or explicit ``leaf`` may be resolved when a taxonomy is supplied.
        """
        source = Path(path).expanduser().resolve()
        try:
            text = source.read_text(encoding="utf-8")
        except OSError as exc:
            raise RubricError(f"cannot read detector rubric {source}: {exc}") from exc

        metadata, body = _split_markdown(text, source)
        unknown = set(metadata) - _FRONTMATTER_KEYS
        if unknown:
            names = ", ".join(repr(str(name)) for name in sorted(unknown, key=str))
            raise RubricError(f"unknown rubric frontmatter keys: {names}")
        if any(not isinstance(key, str) for key in metadata):
            raise RubricError("rubric frontmatter keys must be strings")

        rubric_id = _nonblank_string(metadata.get("id", source.stem), "rubric id")
        rubric_code = metadata.get("code")
        if rubric_code is not None:
            rubric_code = _nonblank_string(rubric_code, "rubric code")
        file_version = metadata.get("version")
        if "version" in metadata and not isinstance(file_version, str):
            raise RubricError(
                "rubric version must be a nonblank string; quote date-shaped YAML versions"
            )
        if (
            file_version is not None
            and version is not None
            and file_version.strip() != version.strip()
        ):
            raise RubricError("rubric version disagrees with the explicit version")
        resolved_version = file_version if file_version is not None else version
        resolved_version = _nonblank_string(resolved_version, "rubric version")

        evidence_scope = metadata.get("evidence_scope", "trace_only")
        if not isinstance(evidence_scope, str) or evidence_scope not in _EVIDENCE_SCOPES:
            raise RubricError("rubric evidence_scope must be 'trace_only' or 'with_outcome'")
        criteria = _parse_criteria(metadata.get("criteria", []))
        subtypes = _parse_subtypes(metadata.get("subtypes", []))

        frontmatter_leaf = metadata.get("leaf")
        if "leaf" in metadata:
            frontmatter_leaf = _nonblank_string(frontmatter_leaf, "rubric leaf")
        bound_leaf = _bind_leaf(taxonomy, leaf, frontmatter_leaf)
        unbound_leaf_id = (
            frontmatter_leaf
            if frontmatter_leaf is not None
            else leaf
            if isinstance(leaf, str)
            else None
        )
        taxonomy_sha256 = (
            taxonomy.content_sha256
            if taxonomy is not None and bound_leaf is not None
            else None
        )

        return cls(
            rubric_id=rubric_id,
            version=resolved_version,
            body=body,
            rubric_code=rubric_code,
            evidence_scope=cast(EvidenceScope, evidence_scope),
            criteria=criteria,
            subtypes=subtypes,
            taxonomy_sha256=taxonomy_sha256,
            leaf_id=bound_leaf.id if bound_leaf is not None else unbound_leaf_id,
            leaf_code=(
                bound_leaf.code or bound_leaf.id
                if bound_leaf is not None
                else None
            ),
            leaf_label=bound_leaf.label if bound_leaf is not None else None,
            source=str(source),
        )

    @classmethod
    def selectors_from_markdown(cls, path: str | Path) -> frozenset[str]:
        """Return a Markdown rubric's declared ID/code without requiring its version."""
        source = Path(path).expanduser().resolve()
        try:
            text = source.read_text(encoding="utf-8")
        except OSError as exc:
            raise RubricError(f"cannot read detector rubric {source}: {exc}") from exc
        metadata, _body = _split_markdown(text, source)
        rubric_id = _nonblank_string(metadata.get("id", source.stem), "rubric id")
        code = metadata.get("code")
        return frozenset(
            {
                rubric_id,
                *(
                    [_nonblank_string(code, "rubric code")]
                    if code is not None
                    else []
                ),
            }
        )

    @classmethod
    def from_taxonomy(cls, taxonomy: Taxonomy, leaf: TaxonomyNode) -> DetectorRubric:
        """Build the default rubric for one taxonomy leaf."""
        bound_leaf = _resolve_leaf(taxonomy, leaf.id)
        if bound_leaf != leaf:
            raise RubricError(f"leaf {leaf.id!r} does not match the supplied taxonomy")
        return cls(
            rubric_id=f"taxonomy:{leaf.id}",
            version=taxonomy.version,
            body=f"{leaf.label}: {leaf.criterion()}",
            rubric_code=leaf.code or leaf.id,
            taxonomy_sha256=taxonomy.content_sha256,
            leaf_id=leaf.id,
            leaf_code=leaf.code or leaf.id,
            leaf_label=leaf.label,
            source="taxonomy",
        )

    @classmethod
    def from_taxonomy_leaf(cls, taxonomy: Taxonomy, leaf: TaxonomyNode) -> DetectorRubric:
        """Build the default rubric for one taxonomy leaf."""
        return cls.from_taxonomy(taxonomy, leaf)


def bundled_rubrics() -> dict[str, str]:
    """Map bundled detector rubric IDs and codes to their packaged Markdown paths."""
    if not BUNDLED_RUBRICS_DIR.is_dir():
        return {}
    mapping: dict[str, str] = {}
    for path in sorted(BUNDLED_RUBRICS_DIR.glob("*.md")):
        for selector in DetectorRubric.selectors_from_markdown(path):
            if selector in mapping:
                raise RubricError(
                    f"duplicate bundled detector rubric selector {selector!r}: "
                    f"{mapping[selector]} and {path}"
                )
            mapping[selector] = str(path)
    return mapping


def _split_markdown(text: str, source: Path) -> tuple[dict[Any, Any], str]:
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        return {}, _nonblank_string(text, "rubric body")
    try:
        closing = lines.index("---", 1)
    except ValueError as exc:
        raise RubricError(f"unterminated YAML frontmatter in detector rubric {source}") from exc
    yaml_text = "\n".join(lines[1:closing])
    try:
        metadata = yaml.load(yaml_text, Loader=_StrictSafeLoader)
    except RubricError:
        raise
    except yaml.YAMLError as exc:
        raise RubricError(f"invalid YAML frontmatter in detector rubric {source}: {exc}") from exc
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise RubricError("rubric frontmatter must be a YAML object")
    return metadata, _nonblank_string("\n".join(lines[closing + 1 :]), "rubric body")


def _parse_criteria(value: object) -> tuple[RubricCriterion, ...]:
    if not isinstance(value, list):
        raise RubricError("rubric criteria must be a list of objects")
    criteria: list[RubricCriterion] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise RubricError(f"rubric criteria[{index}] must be an object")
        if set(item) != _CRITERION_KEYS:
            raise RubricError(f"rubric criteria[{index}] must contain exactly id and description")
        criteria.append(
            RubricCriterion(
                id=_nonblank_string(item["id"], f"rubric criteria[{index}].id"),
                description=_nonblank_string(
                    item["description"],
                    f"rubric criteria[{index}].description",
                ),
            )
        )
    ids = [criterion.id for criterion in criteria]
    if len(set(ids)) != len(ids):
        raise RubricError("rubric criterion ids must be unique")
    return tuple(criteria)


def _parse_subtypes(value: object) -> tuple[RubricSubtype, ...]:
    if not isinstance(value, list):
        raise RubricError("rubric subtypes must be a list of objects")
    subtypes: list[RubricSubtype] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise RubricError(f"rubric subtypes[{index}] must be an object")
        if set(item) != _SUBTYPE_KEYS:
            raise RubricError(f"rubric subtypes[{index}] must contain exactly id and description")
        subtypes.append(
            RubricSubtype(
                id=_nonblank_string(item["id"], f"rubric subtypes[{index}].id"),
                description=_nonblank_string(
                    item["description"],
                    f"rubric subtypes[{index}].description",
                ),
            )
        )
    ids = [subtype.id for subtype in subtypes]
    if len(set(ids)) != len(ids):
        raise RubricError("rubric subtype ids must be unique")
    return tuple(subtypes)


def _bind_leaf(
    taxonomy: Taxonomy | None,
    explicit: TaxonomyNode | str | None,
    frontmatter: str | None,
) -> TaxonomyNode | None:
    if taxonomy is None:
        if isinstance(explicit, TaxonomyNode):
            if not explicit.is_leaf:
                raise RubricError(f"taxonomy node {explicit.id!r} is not a leaf")
            if frontmatter is not None and frontmatter not in {
                explicit.id,
                explicit.code,
                explicit.label,
            }:
                raise RubricError("rubric leaf disagrees with the explicit leaf")
            return explicit
        if explicit is not None:
            explicit_id = _nonblank_string(explicit, "explicit rubric leaf")
            if frontmatter is not None and frontmatter != explicit_id:
                raise RubricError("rubric leaf disagrees with the explicit leaf")
        return None

    references = [reference for reference in (frontmatter, explicit) if reference is not None]
    if not references:
        return None
    resolved = [
        _resolve_leaf(taxonomy, reference.id if isinstance(reference, TaxonomyNode) else reference)
        for reference in references
    ]
    if any(candidate.id != resolved[0].id for candidate in resolved[1:]):
        raise RubricError("rubric leaf disagrees with the explicit leaf")
    if isinstance(explicit, TaxonomyNode) and explicit != resolved[0]:
        raise RubricError(f"leaf {explicit.id!r} does not match the supplied taxonomy")
    return resolved[0]


def _resolve_leaf(taxonomy: Taxonomy, reference: str) -> TaxonomyNode:
    exact = [node for node in taxonomy.walk() if reference in {node.id, node.code}]
    if not exact:
        normalized = reference.strip().casefold()
        exact = [node for node in taxonomy.walk() if node.label.strip().casefold() == normalized]
    if not exact:
        raise RubricError(f"unknown taxonomy leaf: {reference}")
    if len(exact) > 1:
        raise RubricError(f"ambiguous taxonomy leaf: {reference}")
    leaf = exact[0]
    if not leaf.is_leaf:
        raise RubricError(f"taxonomy node {reference!r} is not a leaf")
    return leaf
