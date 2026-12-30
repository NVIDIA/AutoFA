# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contrastive corpus-level statistics over trajectory surfaces."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from typing import Any

from autofa.data.parquet_store import _is_correct
from autofa.data.trace_fields import surface_byte_shares
from autofa.data.trajectory import parse_trajectory

_ERROR_RE = re.compile(
    r"(?:Error|Exception|Traceback|FAILED|AssertionError|exit code[=:]?\s*(?!0+\b)\d+|"
    r"No such file|Permission denied|ModuleNotFoundError)[^\n]{0,120}",
    re.I,
)
_NORMALIZE_RE = (
    (re.compile(r"/[^\s:]+"), "<path>"),
    (re.compile(r"\b0x[0-9a-f]+\b", re.I), "<hex>"),
    (re.compile(r"\b[0-9a-f]{8,}\b", re.I), "<hash>"),
    (re.compile(r"\bline \d+\b", re.I), "line N"),
    (re.compile(r"\b\d+\b"), "N"),
)


def _normalize_error(s: str) -> str:
    out = " ".join(s.split())
    for pat, repl in _NORMALIZE_RE:
        out = pat.sub(repl, out)
    return out[:160]


# ATIF fields that say where a result belongs, not what the tool returned.
_ROUTING_FIELDS = {"source_call_id", "subagent_trajectory_ref"}
# Words that tools put in an error field to say there was no error.
_NO_ERROR = {"none", "null", "nil", "n/a", "false", "no", "0", "ok", "success"}


def _observation_texts(value: Any, path: str = "") -> Iterator[str]:
    """Yield the texts of a tool result to scan for errors, decoded JSON included.

    A field whose name reports an error is prefixed with its path, so
    ``{"error": {"message": "mailbox full"}}`` reads ``error.message: mailbox full``.
    Values such as ``"error": null`` or ``"error": "none"`` report nothing, and the raw copy that
    parsing keeps beside a decoded value would count it twice.
    """
    if isinstance(value, dict):
        for key, child in value.items():
            name = str(key)
            if name in _ROUTING_FIELDS:
                continue
            if not (name.endswith("_raw") and name.removesuffix("_raw") in value):
                yield from _observation_texts(child, f"{path}.{name}" if path else name)
    elif isinstance(value, list):
        for child in value:
            yield from _observation_texts(child, path)
    elif value:
        text = str(value)
        named = _ERROR_RE.search(path) and not _ERROR_RE.search(text)
        if named and text.strip().casefold() in _NO_ERROR:
            return
        yield f"{path}: {text}" if named else text


def _response_text(item: dict[str, Any]) -> str:
    for key in ("response_text", "generation"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def contrastive_corpus_stats(
    items: Iterable[dict[str, Any]],
    *,
    max_error_sigs: int = 20,
) -> dict[str, Any]:
    """Fail-vs-pass lift over tools, step counts, surfaces, and error signatures.

    Lift for a feature f is ``P(fail|f) / P(fail)``. Values >1 mean the feature
    is enriched in failures. These stats suggest WHERE to look — not the detector
    itself (high-lift tokens piped into a regex are shallow proxies).

    The length of a trajectory that does not parse is unknown, so ``steps`` leaves it out:
    ``n_fail`` and ``n_pass`` there count the trajectories behind each mean, and the mean
    is ``None`` when there are none.
    """
    items_list = list(items)
    n = len(items_list)
    if n == 0:
        return {"n_sampled": 0, "base_fail_rate": 0.0, "tools": [], "hint": "empty sample"}

    n_fail = sum(1 for it in items_list if not _is_correct(it))
    base = n_fail / n if n else 0.0

    tool_fail: Counter[str] = Counter()
    tool_pass: Counter[str] = Counter()
    step_fail: list[int] = []
    step_pass: list[int] = []
    surface_fail: dict[str, list[int]] = defaultdict(list)
    surface_pass: dict[str, list[int]] = defaultdict(list)
    err_fail: Counter[str] = Counter()
    err_pass: Counter[str] = Counter()
    # Lift is P(fail|f) over items, so count each item once per feature.
    tool_fail_items: Counter[str] = Counter()
    tool_pass_items: Counter[str] = Counter()
    err_fail_items: Counter[str] = Counter()
    err_pass_items: Counter[str] = Counter()
    parsed = 0

    for it in items_list:
        fail = not _is_correct(it)
        text = _response_text(it)
        shares = surface_byte_shares(it)
        bucket = surface_fail if fail else surface_pass
        for s, nbytes in shares.items():
            bucket[s].append(nbytes)

        result = parse_trajectory(text) if text else None
        if result and result.ok:
            parsed += 1
            n_steps = result.n_steps
            (step_fail if fail else step_pass).append(n_steps)
            for t in result.tools:
                (tool_fail if fail else tool_pass)[t.name] += t.count
                (tool_fail_items if fail else tool_pass_items)[t.name] += 1
            # Error signatures from observations
            item_sigs: set[str] = set()
            for step in result._steps or []:
                for obs in _observation_texts(step.get("observation")):
                    for m in _ERROR_RE.findall(obs):
                        sig = _normalize_error(m)
                        if len(sig) >= 8:
                            (err_fail if fail else err_pass)[sig] += 1
                            item_sigs.add(sig)
            (err_fail_items if fail else err_pass_items).update(item_sigs)

    def _lift(n_f: int, n_p: int) -> float | None:
        total = n_f + n_p
        if total == 0 or base <= 0:
            return None
        p_fail_given = n_f / total
        return round(p_fail_given / base, 3)

    def _mean(xs: list[int]) -> float:
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    all_tools = set(tool_fail) | set(tool_pass)
    tools_out = []
    for name in sorted(all_tools, key=lambda t: -(tool_fail[t] + tool_pass[t])):
        nf, np_ = tool_fail[name], tool_pass[name]
        tools_out.append(
            {
                "name": name,
                "n_fail_uses": nf,
                "n_pass_uses": np_,
                "lift": _lift(tool_fail_items[name], tool_pass_items[name]),
            }
        )

    surfaces_out = {}
    for s in sorted(set(surface_fail) | set(surface_pass)):
        surfaces_out[s] = {
            "mean_bytes_fail": _mean(surface_fail.get(s, [])),
            "mean_bytes_pass": _mean(surface_pass.get(s, [])),
            "present_fail": len(surface_fail.get(s, [])),
            "present_pass": len(surface_pass.get(s, [])),
        }

    err_out = []
    for sig, nf in err_fail.most_common(max_error_sigs):
        np_ = err_pass.get(sig, 0)
        err_out.append({"signature": sig, "n_fail": nf, "n_pass": np_,
                        "lift": _lift(err_fail_items[sig], err_pass_items[sig])})

    return {
        "n_sampled": n,
        "n_fail": n_fail,
        "n_pass": n - n_fail,
        "n_parsed": parsed,
        "base_fail_rate": round(base, 4),
        "steps": {
            "mean_fail": _mean(step_fail) if step_fail else None,
            "mean_pass": _mean(step_pass) if step_pass else None,
            "n_fail": len(step_fail),
            "n_pass": len(step_pass),
        },
        "tools": tools_out[:40],
        "surfaces": surfaces_out,
        "error_signatures": err_out,
        "hint": (
            "Lift > 1 means the feature is enriched in failures — use it to decide "
            "WHERE to look (which surface / tool / error), not as the detector itself. "
            "Piping a high-lift token into a bare regex is a shallow proxy and will be rejected."
        ),
    }
