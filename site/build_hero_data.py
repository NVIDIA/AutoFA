#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the project page's hero data from the published example reports.

Usage: python3 build_hero_data.py <example_reports dir> <output dir>
"""

import json
import sys
from pathlib import Path

RUNS = ("super", "glm", "inkling")


def load_report(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    start = text.index(">", text.index('id="report-data"')) + 1
    return json.loads(text[start : text.index("</script>", start)])


def build(report: dict) -> dict:
    (cell,) = report["source_cells"]
    modes: dict[str, dict] = {}
    failures = []
    for row in report["rollouts"]:
        (judgment,) = row["judgments"]
        code = row["selected_code"]
        mode = modes.setdefault(
            code, {"name": row["display_mode"], "fault": row["fault_side"], "count": 0}
        )
        mode["count"] += 1
        event = judgment.get("critical_event") or {}
        ref = event.get("event_ref")
        if isinstance(ref, dict):
            ref = ref.get("event_idx")
        chain = judgment.get("causal_chain_display") or []
        failures.append(
            {
                "mode": code,
                "task": row["task_id"],
                "repeat": row["repeat"],
                "seen": judgment.get("observed_system_failure") or "",
                "cause": event.get("failure") or "",
                "at": ref,
                "chain": [[c["source_label"], c["claim"], c["evidence"]] for c in chain],
            }
        )
    terms = {t["code"]: t["definition"] for t in report["taxonomy_terms"]}
    for code, mode in modes.items():
        mode["definition"] = terms.get(code, "")
    expected = cell["population_failures"]
    if len(failures) != expected:
        raise SystemExit(f"{len(failures)} failures, but the report counts {expected}")
    return {
        "scored": cell["population_scored"],
        "failed": cell["population_failures"],
        "modes": modes,
        "failures": failures,
    }


def main() -> None:
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        data = build(load_report(source / f"{run}.html"))
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        (output / f"{run}.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
