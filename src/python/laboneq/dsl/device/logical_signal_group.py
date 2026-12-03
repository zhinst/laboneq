# Copyright 2022 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import attrs
from typing_extensions import deprecated

import laboneq.core.path as qct_path
from laboneq.core.utilities.dsl_dataclass_decorator import classformatter
from laboneq.dsl.calibration._calibration_info import calibration_info

if TYPE_CHECKING:
    from laboneq.dsl.device.io_units import LogicalSignal


@classformatter
@attrs.define
class LogicalSignalGroup:
    """Group of logical signals. This could be used as a qubit representation with
    multiple logical signals driving a single qubit.
    """

    uid: str = attrs.field(default=None)
    logical_signals: dict[str, LogicalSignal] = attrs.field(factory=dict)

    def get_calibration(self):
        """Retrieve the calibration of the logical signal group."""
        return {
            self.path
            + qct_path.Separator
            + logical_signal.name: logical_signal.calibration
            for logical_signal in self.logical_signals.values()
            if logical_signal.is_calibrated()
        }

    def reset_calibration(self):
        """Reset the calibration on all the logical signals of the group."""
        for logical_signal in self.logical_signals.values():
            logical_signal.reset_calibration()

    @deprecated(
        "`LogicalSignalGroup.list_calibratables()` is deprecated."
        " Use `LogicalSignalGroup.get_calibration()` instead.",
        category=FutureWarning,
    )
    def list_calibratables(self):
        return {
            signal.path: calibration_info(signal.is_calibrated())
            for signal in self.logical_signals.values()
        }

    @property
    def path(self):
        return qct_path.LogicalSignalGroups_Path_Abs + qct_path.Separator + self.uid
