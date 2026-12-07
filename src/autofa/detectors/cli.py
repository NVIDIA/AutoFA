# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``autofa detect`` command line."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from autofa.data.cohort import (
    Cohort,
    add_cohort_arguments,
    cohort_options,
    cohorts_root,
    load_cohort,
    prepare_data,
    refine_cohort,
    resolve_inputs,
    save_cohort,
    select_cohort,
)
from autofa.data.outcomes import evaluation_outcome, is_healthy_scored
from autofa.data.remote_api import DataApiClient
from autofa.taxonomy.classifier import TaxonomyClassifier, incident_identity
from autofa.taxonomy.cli import (
    DATA_API_TIMEOUT_SECONDS,
    DEFAULT_WORKERS,
    JUDGE_TIMEOUT_SECONDS,
    build_classifier,
    dataset_batches,
    json_sha256,
    load_cache,
    outcome_sources,
    parse_agentic_max_turns,
    parse_judge_param,
    preflight_classifier,
    prepared_cache_needs_refresh,
    rollout_in_shard,
    source_identity,
    stop_on_fatal_error,
    write_cache,
)
from autofa.taxonomy.cli import (
    cache_path as detector_cache_path,
)
from autofa.taxonomy.judge_context import resolve_window_budget
from autofa.taxonomy.pipeline import prepare_rollout
from autofa.taxonomy.schema import TaxonomyError
from autofa.taxonomy.trace_digest import DEFAULT_JUDGEMENT_CHARACTER_BUDGET
from autofa.taxonomy.trace_windows import TraceWindowingError
from autofa.util.cancellation import Cancellation, cancellation_scope

from .agentic import AgenticDetector
from .detector import Detector, resolve_leaf
from .pipeline import can_detect_prepared, detect_prepared, detector_evidence_view
from .record import (
    DetectionIdentity,
    append_detection,
    completed_detection_identities,
    detection_output_lock,
    detection_record,
    read_detections,
    summarize_detections,
)
from .rubric import DetectorRubric, bundled_rubrics

log = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    incoming = list(sys.argv[1:] if argv is None else argv)
    return detect_main(incoming)


def build_detect_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autofa detect",
        description="Run one or more independent detectors over evaluation rollouts.",
        epilog=(
            "Successful and failed scored rollouts are included by default.\n\n"
            "examples:\n"
            "  autofa detect OWN-IF --api-run RUN_ID --all\n"
            "  autofa detect OWN-IF OWN-SAT --input ./eval-results --resume\n"
            "  autofa detect OWN-SAT --api-run RUN_ID --first-pass agentic"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "rubrics",
        nargs="+",
        metavar="RUBRIC",
        help="Taxonomy leaf code, id or label, or a standalone Markdown rubric",
    )
    add_cohort_arguments(
        parser,
        limit_help="Inspect at most N pending rollouts after shard and resume filtering",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Use every matching rollout (the default unless selection limits are supplied)",
    )
    parser.add_argument("--api-base", dest="api_base_url", default=None)
    parser.add_argument("--taxonomy", metavar="FILE")
    parser.add_argument(
        "--first-pass",
        choices=("llm", "agentic"),
        help="llm, or agentic with Claude Code or Codex (default: Settings)",
    )
    parser.add_argument(
        "--second-pass",
        choices=("off", "llm", "agentic"),
        default="off",
        help="optional LLM or agentic review of the first detector verdict (default: off)",
    )
    parser.add_argument(
        "--review-on",
        choices=("all", "flagged"),
        default="all",
        help="review all results or only observed, uncertain, or candidate-bearing results",
    )
    parser.add_argument("--judge-model", metavar="MODEL")
    parser.add_argument(
        "--agentic-max-turns",
        type=parse_agentic_max_turns,
        default=argparse.SUPPRESS,
        metavar="N|none",
        help="advanced override for agentic tool calls; omitted uses the configured default",
    )
    parser.add_argument(
        "--judge-param",
        dest="judge_params",
        action="append",
        default=[],
        type=_judge_param,
        metavar="KEY=VALUE",
    )
    parser.add_argument("--timeout", type=float, default=JUDGE_TIMEOUT_SECONDS)
    parser.add_argument(
        "--rubric",
        action="append",
        default=[],
        metavar="SELECTOR=FILE",
        help="Markdown rubric override; repeatable",
    )
    parser.add_argument(
        "--rubric-version",
        action="append",
        default=[],
        metavar="SELECTOR=VERSION",
        help="Version for a Markdown rubric override; repeatable",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache", dest="evidence_cache", type=Path, metavar="DIR")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", help="Save results under this AutoFA run directory")
    parser.add_argument("--output", metavar="PATH")
    advanced = parser.add_argument_group("advanced")
    advanced.add_argument("--workers", type=int, default=DEFAULT_WORKERS, metavar="N")
    advanced.add_argument("--shard-count", type=int, default=1, metavar="N")
    advanced.add_argument("--shard-index", type=int, default=0, metavar="I")
    advanced.add_argument(
        "--window-workers",
        type=int,
        default=1,
        metavar="N",
        help="Judge up to N trace windows of one rollout concurrently (default 1)",
    )
    advanced.add_argument(
        "--window-max-chars",
        dest="max_characters",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Trace characters per judge call (default: sized from the judge's advertised "
            f"input limit, else {DEFAULT_JUDGEMENT_CHARACTER_BUDGET:,})"
        ),
    )
    return parser


def detect_main(argv: Sequence[str] | None = None, *, config: Any | None = None) -> int:
    parser = build_detect_parser()
    incoming = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(incoming)
    args.sample_explicit = any(
        value == "--sample" or value.startswith("--sample=") for value in incoming
    )
    try:
        _validate_args(args)
        from autofa.config import load_config

        cfg = config or load_config()
        args._defer_judge_preflight = True
        classifier = build_classifier(args, config=cfg)
        rubrics = _rubrics(args, cfg, classifier.taxonomy)
        api = DataApiClient(
            args.api_base_url or cfg.data_api_base_url,
            timeout=DATA_API_TIMEOUT_SECONDS,
        )
        cohort = _select(args, parser, api)
        _validate_cohort(cohort)
        for source in cohort.sources:
            count = cohort.count(source["run_id"])
            print(f"{source['kind']} run {source['run_id']}: {count} rollout(s)")
        if cohort.empty:
            print("No rollouts matched")
            return 0
        if args.dry_run:
            return 0
        preflight_classifier(classifier)
        budget = resolve_window_budget(
            args.max_characters,
            classifier.provider if classifier.first_pass == "llm" else None,
        )
        args.max_characters = budget.characters
        print(f"autofa detect: {budget.describe()}")
        detectors = [
            _detector(
                classifier,
                rubric,
                window_workers=args.window_workers,
                review_on=args.review_on,
            )
            for rubric in rubrics
        ]
        destination = _output_path(args.output, args.run, cohort)
        with detection_output_lock(destination):
            previous = _previous_records(destination, resume=args.resume)
            save_cohort(cohort)
            prepared_data = prepare_data(cohort, api=api, activity=print)
            return _run_detection(
                args,
                cohort,
                prepared_data.reference_data,
                api,
                detectors,
                destination,
                previous,
            )
    except (OSError, RuntimeError, TaxonomyError, ValueError) as exc:
        print(f"autofa detect: {exc}", file=sys.stderr)
        return 2


def _judge_param(text: str) -> tuple[str, Any]:
    return parse_judge_param(text)


def _assignment(values: Sequence[str], option: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in values:
        key, separator, value = raw.partition("=")
        if not separator or not key.strip() or not value.strip():
            raise ValueError(f"{option} requires SELECTOR=VALUE")
        if key.strip() in result:
            raise ValueError(f"{option} repeats {key.strip()!r}")
        result[key.strip()] = value.strip()
    return result


def _detector(
    classifier: TaxonomyClassifier,
    rubric: DetectorRubric,
    *,
    window_workers: int = 1,
    review_on: Literal["all", "flagged"] = "all",
) -> Detector | AgenticDetector:
    if classifier.first_pass == "agentic":
        if classifier.second_pass != "off":
            raise ValueError("agentic detection does not support a second pass")
        assert classifier.agentic_provider is not None
        taxonomy = classifier.taxonomy if rubric.taxonomy_sha256 is not None else None
        return AgenticDetector(taxonomy, classifier.agentic_provider, rubric)
    assert classifier.provider is not None
    if classifier.second_pass not in {"off", "llm", "agentic"}:
        raise ValueError("LLM detection supports second-pass off, llm, or agentic")
    second_pass = cast(Literal["off", "llm", "agentic"], classifier.second_pass)
    taxonomy = classifier.taxonomy if rubric.taxonomy_sha256 is not None else None
    agentic_reviewer = None
    if second_pass == "agentic":
        assert classifier.agentic_provider is not None
        agentic_reviewer = AgenticDetector(taxonomy, classifier.agentic_provider, rubric)
    return Detector(
        taxonomy,
        classifier.provider,
        rubric,
        second_pass=second_pass,
        review_on=review_on,
        agentic_reviewer=agentic_reviewer,
        window_workers=window_workers,
    )


def _rubrics(args: argparse.Namespace, cfg: Any, taxonomy: Any) -> list[DetectorRubric]:
    raw_overrides = {
        **bundled_rubrics(),
        **dict(cfg.detector_rubrics),
        **_assignment(args.rubric, "--rubric"),
    }
    raw_versions = {
        **dict(cfg.detector_rubric_versions),
        **_assignment(args.rubric_version, "--rubric-version"),
    }
    overrides, standalone = _configured_rubrics(taxonomy, raw_overrides)
    standalone_version_selectors = set(standalone)
    for value in args.rubrics:
        if _is_markdown(value):
            standalone_version_selectors.update(
                {
                    value,
                    str(Path(value).expanduser()),
                    Path(value).stem,
                    *DetectorRubric.selectors_from_markdown(value),
                }
            )
    direct_versions = {
        selector: version
        for selector, version in raw_versions.items()
        if _is_markdown(selector) or selector in standalone_version_selectors
    }
    versions = _leaf_map(
        taxonomy,
        {
            selector: version
            for selector, version in raw_versions.items()
            if selector not in direct_versions
        },
        "rubric version",
    )
    result: list[DetectorRubric] = []
    seen_ids: dict[str, str] = {}
    seen_codes: dict[str, str] = {}
    for value in args.rubrics:
        standalone_path = standalone.get(value)
        if _is_markdown(value) or standalone_path is not None:
            path = str(Path(standalone_path or value).expanduser())
            version_selectors = {
                value,
                path,
                Path(value).stem,
                *DetectorRubric.selectors_from_markdown(path),
            }
            selected_versions = {
                direct_versions[selector]
                for selector in version_selectors
                if selector in direct_versions
            }
            if len(selected_versions) > 1:
                raise ValueError(
                    f"rubric versions disagree for {path}: {sorted(selected_versions)}"
                )
            version = next(iter(selected_versions), None)
            rubric = DetectorRubric.from_markdown(
                path,
                version=version,
                taxonomy=taxonomy,
            )
            if standalone_path is not None and value not in {
                rubric.rubric_id,
                rubric.rubric_code,
            }:
                raise ValueError(
                    f"standalone rubric selector {value!r} matches neither "
                    f"id {rubric.rubric_id!r} nor code {rubric.rubric_code!r}"
                )
            _record_rubric(rubric, seen_ids, seen_codes)
            result.append(rubric)
            continue
        leaf = resolve_leaf(taxonomy, value)
        code = leaf.code or leaf.id
        path = overrides.get(leaf.id)
        version = versions.get(leaf.id)
        if path is None and version is not None:
            raise ValueError(f"rubric version for {code} has no Markdown override")
        if path is None:
            rubric = DetectorRubric.from_taxonomy(taxonomy, leaf)
            if (leaf.code or leaf.id) == "OWN-SAT":
                log.warning(
                    "OWN-SAT uses the legacy taxonomy criterion without rubric criteria; "
                    "use PT (or an explicit Markdown override) for criteria-based Premature "
                    "Termination"
                )
        else:
            rubric = DetectorRubric.from_markdown(
                path,
                taxonomy=taxonomy,
                leaf=leaf,
                version=version,
            )
        _record_rubric(rubric, seen_ids, seen_codes)
        result.append(rubric)
    return result


def _record_rubric(
    rubric: DetectorRubric,
    seen_ids: dict[str, str],
    seen_codes: dict[str, str],
) -> None:
    if rubric.rubric_id in seen_ids:
        raise ValueError(
            f"duplicate detector rubric id {rubric.rubric_id!r} "
            f"({seen_ids[rubric.rubric_id]} and {rubric.source})"
        )
    previous = seen_codes.get(rubric.code)
    if previous is not None:
        raise ValueError(
            f"rubric code {rubric.code!r} is shared by {previous!r} and "
            f"{rubric.rubric_id!r}"
        )
    seen_ids[rubric.rubric_id] = rubric.source
    seen_codes[rubric.code] = rubric.rubric_id


def _is_markdown(value: str) -> bool:
    return Path(value).suffix.lower() in {".md", ".markdown"}


def _configured_rubrics(
    taxonomy: Any,
    values: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    taxonomy_overrides: dict[str, str] = {}
    standalone: dict[str, str] = {}
    for selector, path in values.items():
        try:
            leaf = resolve_leaf(taxonomy, selector)
        except TaxonomyError:
            if not _is_markdown(path):
                raise ValueError(
                    f"standalone rubric {selector!r} must point to a Markdown file"
                ) from None
            if selector in standalone:
                raise ValueError(
                    f"rubric is configured more than once for {selector}"
                ) from None
            standalone[selector] = path
            continue
        if leaf.id in taxonomy_overrides:
            raise ValueError(
                f"rubric is configured more than once for {leaf.code or leaf.id}"
            )
        taxonomy_overrides[leaf.id] = path
    return taxonomy_overrides, standalone


def _leaf_map(taxonomy: Any, values: Mapping[str, str], noun: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for value, setting in values.items():
        leaf = resolve_leaf(taxonomy, value)
        if leaf.id in result:
            raise ValueError(f"{noun} is configured more than once for {leaf.code or leaf.id}")
        result[leaf.id] = setting
    return result


def _select(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    api: DataApiClient,
) -> Cohort:
    input_kind, inputs = resolve_inputs(args.input)
    if input_kind == "taxonomy":
        parser.error("detectors require rollout evidence, not taxonomy results")
    if input_kind == "selection" and any(
        (args.api_run, args.model, args.benchmark, args.runs_where, args.latest, args.where)
    ):
        parser.error("saved selections cannot be combined with run or advanced WHERE filters")
    if args.all and args.per_run:
        parser.error("--all cannot be combined with --per-run")
    options = cohort_options(args)
    options["healthy_scored"] = True
    options["failures"] = False
    if input_kind == "local":
        options["folders"] = inputs
    has_source = any(
        (
            inputs,
            options["api_runs"],
            options.get("folders"),
            options["models"],
            options["benchmarks"],
            options["runs_where"],
            options["latest"],
        )
    )
    if not has_source:
        parser.error("pass --input, --api-run, --model, --benchmark, --runs-where or --latest")
    if args.per_run and not args.sample_explicit:
        options["sample"] = "random"
    if options["sample"] == "random" and not options["per_run"]:
        parser.error("--sample random requires --per-run")
    if args.seed and options["sample"] != "random":
        parser.error("--seed requires random sampling")
    options["limit"] = 0
    if input_kind == "selection":
        return refine_cohort(
            load_cohort(inputs[0]),
            tasks=options["tasks"],
            rewards=options["rewards"],
            per_run=options["per_run"],
            sample=options["sample"],
            seed=options["seed"],
            api=api,
        )
    return select_cohort(**options, api=api)


def _validate_args(args: argparse.Namespace) -> None:
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be between 0 and shard-count - 1")
    if args.shard_count > 1 and not args.output and not args.dry_run:
        raise ValueError("sharded detection requires --output")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.window_workers < 1:
        raise ValueError("--window-workers must be at least 1")
    if args.max_characters is not None and args.max_characters < 1:
        raise ValueError("--window-max-chars must be positive")


def _validate_cohort(cohort: Cohort) -> None:
    if any(source.get("selection") == "all" for source in cohort.sources):
        raise ValueError("saved whole-run selections must be refined to rollout identities")
    for row in cohort.rows:
        if not is_healthy_scored(row):
            raise ValueError(
                "selection contains an unscored or unhealthy rollout: "
                f"{row.get('run_id')}:{row.get('task_id')}:{row.get('repeat')}"
            )


def _previous_records(destination: Path, *, resume: bool) -> list[dict[str, Any]]:
    records = read_detections(
        destination,
        tolerate_truncated_final=resume,
        repair_truncated_final=resume,
    )
    if records and not resume:
        raise ValueError(f"{destination} already exists; pass --resume or choose another output")
    return records


@dataclass(frozen=True)
class _DetectionWork:
    args: argparse.Namespace
    sources: Mapping[str, Any]
    source_identities: Mapping[str, str]
    detectors: tuple[Detector | AgenticDetector, ...]
    completed: frozenset[DetectionIdentity]

    def process(
        self,
        item: dict[str, Any],
        run_id: str,
    ) -> list[tuple[dict[str, Any], Detector | AgenticDetector]]:
        prepared = _prepare_item(
            self.args,
            item,
            run_id,
            self.sources[run_id],
            self.source_identities[run_id],
        )
        return [
            (detect_prepared(detector, prepared), detector)
            for detector in self.detectors
            if not self.completed
            or _detection_identity(prepared, detector) not in self.completed
        ]


def _run_detection(
    args: argparse.Namespace,
    cohort: Cohort,
    datasets: list[dict[str, Any]],
    api: DataApiClient,
    detectors: list[Detector | AgenticDetector],
    destination: Path,
    previous: list[dict[str, Any]],
) -> int:
    sources = outcome_sources(cohort, api, timeout=DATA_API_TIMEOUT_SECONDS)
    identities = {str(source["run_id"]): source_identity(source) for source in cohort.sources}
    work = _DetectionWork(
        args=args,
        sources=sources,
        source_identities=identities,
        detectors=tuple(detectors),
        completed=completed_detection_identities(previous),
    )
    counts: Counter[str] = Counter()
    attempted = 0
    selected = 0
    skipped = 0
    written: list[dict[str, Any]] = []
    pool = ThreadPoolExecutor(max_workers=args.workers)
    cancellation = Cancellation()
    interrupted = False
    try:
        candidates = iter(_dataset_items(args, datasets))
        futures: set[Future[list[tuple[dict[str, Any], Detector | AgenticDetector]]]] = set()
        exhausted = False
        while True:
            remaining = args.limit - selected if args.limit > 0 else args.workers
            target = min(args.workers, max(0, remaining))
            while not exhausted and len(futures) < target:
                try:
                    run_id, item = next(candidates)
                except StopIteration:
                    exhausted = True
                    break
                with cancellation_scope(cancellation):
                    context = copy_context()
                futures.add(
                    pool.submit(
                        context.run,
                        work.process,
                        item,
                        run_id,
                    )
                )
                attempted += 1
            if not futures:
                break
            done, _pending = wait(futures, return_when=FIRST_COMPLETED)
            futures.difference_update(done)
            fatal: RuntimeError | None = None
            for future in done:
                results = future.result()
                if not results:
                    skipped += 1
                    continue
                selected += 1
                for row, detector in results:
                    counts[row["status"]] += 1
                    written.append(_append_result(destination, row, detector, args))
                    detail = f" {row['error_type']}: {row['error']}" if row.get("error") else ""
                    print(
                        f"[{sum(counts.values())}] {row['status']} "
                        f"{row['rollout_id']} {detector.rubric.code}{detail}"
                    )
                    if fatal is None:
                        try:
                            stop_on_fatal_error(row, list(futures), cancellation)
                        except RuntimeError as exc:
                            fatal = exc
            if fatal is not None:
                raise fatal
    except KeyboardInterrupt:
        interrupted = True
        cancellation.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not interrupted:
            pool.shutdown(wait=True)
    failed = sum(count for status, count in counts.items() if status != "ok")
    print(
        f"examined {attempted} rollout(s), selected {selected}, skipped {skipped} completed; "
        f"wrote {sum(counts.values())} detector record(s) "
        f"to {destination}: {counts['ok']} succeeded, {failed} failed"
    )
    _print_detection_summary(written)
    return 1 if failed else 0


def _dataset_items(
    args: argparse.Namespace,
    datasets: list[dict[str, Any]],
) -> Iterator[tuple[str, dict[str, Any]]]:
    batches = dataset_batches(datasets, batch_size=max(64, args.workers * 4))
    if batches is None:
        raise RuntimeError("prepared detector datasets are unavailable")
    for run_id, batch in batches:
        if batch is None:
            raise RuntimeError(f"prepared detector dataset {run_id} returned no rows")
        for item in batch:
            rollout_id = f"{run_id}:{item['problem_id']}:{int(item.get('run_idx') or 0)}"
            if rollout_in_shard(rollout_id, args.shard_count, args.shard_index):
                yield run_id, item


def _prepare_item(
    args: argparse.Namespace,
    item: dict[str, Any],
    run_id: str,
    source: Any,
    source_identity: str,
) -> dict[str, Any]:
    rollout_id = f"{run_id}:{item['problem_id']}:{int(item.get('run_idx') or 0)}"
    source_sha256 = json_sha256({"source": source_identity, "row": item})
    prepared_cache_path = (
        detector_cache_path(
            _evidence_cache_root(args.evidence_cache, args.max_characters), rollout_id
        )
        if args.evidence_cache
        else None
    )
    if prepared_cache_path is not None and prepared_cache_path.is_file():
        try:
            cached = load_cache(
                prepared_cache_path,
                rollout_id=rollout_id,
                max_characters=args.max_characters,
                source_sha256=source_sha256,
            )
            if (
                cached.get("status") == "prepared"
                and isinstance(cached.get("trace_only_incident_source"), dict)
                and not prepared_cache_needs_refresh(cached)
            ):
                cached["reward"] = item.get("reward")
                cached["evaluation_outcome"] = evaluation_outcome(item)
                return cached
        except (OSError, ValueError):
            pass
    prepared = prepare_rollout(
        item,
        source,
        run_id=run_id,
        max_serialized_characters=args.max_characters,
        retain_trace_only_source=True,
    )
    prepared["reward"] = item.get("reward")
    prepared["evaluation_outcome"] = evaluation_outcome(item)
    prepared["source_sha256"] = source_sha256
    prepared["source_identity_sha256"] = source_identity
    if prepared_cache_path is not None:
        try:
            write_cache(prepared_cache_path, prepared)
        except OSError as exc:
            return {
                **prepared,
                "status": "error",
                "error_type": type(exc).__name__,
                "error": f"cannot write evidence cache {prepared_cache_path}: {exc}",
            }
    return prepared


def _evidence_cache_root(root: Path, max_characters: int) -> Path:
    # Caches built for one window budget are rejected by every other budget, so keep
    # non-default budgets beside the shared default cache instead of overwriting it.
    if max_characters == DEFAULT_JUDGEMENT_CHARACTER_BUDGET:
        return root
    return root / f"window-{max_characters}"


def _detection_identity(
    prepared: dict[str, Any],
    detector: Detector | AgenticDetector,
) -> DetectionIdentity | None:
    if not can_detect_prepared(detector, prepared):
        return None
    rollout_id = str(prepared.get("rollout_id") or "")
    try:
        scoped = detector_evidence_view(detector, prepared)
    except TraceWindowingError:
        return None
    _incident_id, incident_sha256 = incident_identity(scoped.incident)
    return DetectionIdentity(
        rollout_id=rollout_id,
        rubric_sha256=detector.rubric.sha256,
        incident_sha256=incident_sha256,
        evidence_sha256=scoped.sha256,
        taxonomy_sha256=(
            detector.taxonomy.content_sha256 if detector.taxonomy is not None else None
        ),
        judge_configuration_sha256=detector.judge()["configuration_sha256"],
        window_budget=(
            prepared.get("max_serialized_characters")
            if scoped.windows
            and type(prepared.get("max_serialized_characters")) is int
            else None
        ),
    )


def _append_result(
    destination: Path,
    row: dict[str, Any],
    detector: Detector | AgenticDetector,
    args: argparse.Namespace,
) -> dict[str, Any]:
    analysis = dict(row.get("analysis") or {})
    if detector.taxonomy is not None:
        analysis.setdefault("taxonomy_id", detector.taxonomy.taxonomy_id)
        analysis.setdefault("taxonomy_name", detector.taxonomy.name)
        analysis.setdefault("taxonomy_version", detector.taxonomy.version)
        analysis.setdefault("taxonomy_sha256", detector.taxonomy.content_sha256)
    analysis.setdefault("rubric", detector.rubric.to_dict())
    record = detection_record(
        status=row["status"],
        analysis=analysis,
        rollout_id=row["rollout_id"],
        run_id=row["run_id"],
        task_id=row["task_id"],
        repeat=row["repeat"],
        lane=row.get("lane"),
        benchmark=row.get("benchmark"),
        model=row.get("model"),
        agent_ref=row.get("agent_ref"),
        reward=row.get("reward"),
        evaluation_outcome=str(row.get("evaluation_outcome") or "unknown"),
        judge=detector.judge(),
        digest_budget=row.get("digest_budget"),
        window_budget=(
            args.max_characters if analysis.get("windowed") else None
        ),
        evidence_receipt=row.get("evidence_receipt"),
        detection_latency_ms=row.get("detection_latency_ms"),
        judge_attempted=bool(row.get("judge_attempted")),
        selection={
            "shard_count": args.shard_count,
            "shard_index": args.shard_index,
        },
        error_type=row.get("error_type"),
        error=row.get("error"),
    )
    append_detection(destination, record)
    return record


def _print_detection_summary(records: Sequence[dict[str, Any]]) -> None:
    summaries = summarize_detections(records)
    if not summaries:
        return
    print("descriptive counts for records attempted in this command (not calibrated prevalence):")
    for summary in summaries:
        detail = ", ".join(
            f"{name}={summary[name]}"
            for name in ("observed", "not_observed", "insufficient_evidence", "error")
        )
        print(
            f"  {summary['rubric_id']} outcome={summary['evaluation_outcome']} "
            f"review={summary['review_status']}: eligible={summary['eligible']}; {detail}"
        )


def _output_path(output: str | None, run_id: str | None, cohort: Cohort) -> Path:
    if output:
        return Path(output)
    if run_id:
        from autofa.config import runs_root

        return runs_root() / run_id / "detector_observations.jsonl"
    return cohorts_root() / cohort.id / "detector_observations.jsonl"
