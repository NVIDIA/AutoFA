# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relay an MCP stdio connection to the AutoFA process that owns the tools.

Antigravity CLI starts MCP servers as child processes, while AutoFA's tools need the
live dataset and library of the process that started the session. This script is that
child: it authenticates to the parent's private socket and copies lines both ways. It
uses only the standard library and holds no tool logic.
"""

from __future__ import annotations

import os
import socket
import sys
import threading

SOCKET_ENV = "AUTOFA_AGY_BRIDGE_SOCKET"
TOKEN_ENV = "AUTOFA_AGY_BRIDGE_TOKEN"  # The variable's name, not a credential.


def _copy_lines(source, target) -> None:
    for line in source:
        target.write(line)
        target.flush()


def main() -> int:
    path, token = os.environ.get(SOCKET_ENV), os.environ.get(TOKEN_ENV)
    if not path or not token:
        print("AutoFA bridge is not configured", file=sys.stderr)
        return 2
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.connect(path)
    except OSError as exc:
        print(f"AutoFA bridge could not reach its session: {exc}", file=sys.stderr)
        return 1
    with connection, connection.makefile("rwb") as stream:
        stream.write(token.encode() + b"\n")
        stream.flush()
        # The session ends when either side closes; the daemon thread dies with us.
        threading.Thread(
            target=_copy_lines, args=(sys.stdin.buffer, stream), daemon=True,
        ).start()
        try:
            _copy_lines(stream, sys.stdout.buffer)
        except (OSError, ValueError):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
