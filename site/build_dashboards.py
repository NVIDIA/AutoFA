#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy the published example reports for the project page.

Trace links only work where AutoFA serves the traces, so they are blanked.
No finding changes.

Usage: python3 build_dashboards.py <example_reports dir> <output dir>
"""

import re
import sys
from pathlib import Path

TRACE_LINK = re.compile(
    r'("(?:viewer|run_viewer|critical_event|source)_url"\s*:\s*)"/traces/[^"]*"'
)


def main() -> None:
    source, output = map(Path, sys.argv[1:3])
    output.mkdir(parents=True, exist_ok=True)
    for run in ("super", "glm", "inkling"):
        text = TRACE_LINK.sub(r"\1null", (source / f"{run}.html").read_text(encoding="utf-8"))
        if "/traces/" in text:
            raise SystemExit(f"{run}: a trace link was not recognized")
        (output / f"{run}.html").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
