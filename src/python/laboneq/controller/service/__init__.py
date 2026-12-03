# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""Remote controller service for LabOne Q.

This module provides a FastAPI-based REST service that allows running the
LabOne Q controller as a remote service. Clients can connect to this service
to execute experiments without needing direct access to the hardware.

With ``--max-concurrent-experiments`` above 1, the service runs the experiments
of several clients at the same time, and the near-time callbacks registered on
the service can run for several experiments at once. A synchronous callback runs
in a worker thread, at the same time as the callbacks of other experiments. An
async callback runs on the event loop of the service, and other callbacks run
while it awaits. A callback that keeps state between calls must allow for calls
from other experiments in between, and a synchronous callback also for calls at
the same time. The callbacks a client registers on its own session run in the
client.

Example:
    Starting the service::

        python -m laboneq.controller.service --dataserver 192.168.1.50 --host 0.0.0.0 --port 8080

    With pre-registered callbacks::

        python -m laboneq.controller.service --dataserver 192.168.1.50 --callbacks my_callbacks.py
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "create_app",
]


def __getattr__(name: str) -> Any:
    """Lazy imports to avoid importing fastapi at module load time."""
    if name == "create_app":
        from laboneq.controller.service import app as _app

        return getattr(_app, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
