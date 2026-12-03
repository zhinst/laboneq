# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from laboneq.dsl.calibration.signal_calibration import SignalCalibration


def calibration_info(is_calibrated: bool) -> dict:
    return {
        "type": f"{SignalCalibration.__module__}.{SignalCalibration.__qualname__}",
        "is_calibrated": is_calibrated,
    }
