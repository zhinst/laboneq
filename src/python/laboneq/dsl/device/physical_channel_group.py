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
    from laboneq.dsl.device.io_units.physical_channel import PhysicalChannel


@classformatter
@attrs.define
class PhysicalChannelGroup:
    #: Unique identifier.
    uid: str | None = attrs.field(default=None)

    #: The physical channels in this group.
    channels: dict[str, PhysicalChannel] = attrs.field(factory=dict)

    def get_calibration(self):
        """Retrieve the calibration of the physical channel group."""
        return {
            channel.path: channel.calibration
            for channel in self.channels.values()
            if channel.is_calibrated()
        }

    def reset_calibration(self):
        """Reset the calibration on all the logical signals of the group."""
        for channel in self.channels.values():
            channel.reset_calibration()

    @deprecated(
        "`PhysicalChannelGroup.list_calibratables()` is deprecated."
        " Use `PhysicalChannelGroup.get_calibration()` instead.",
        category=FutureWarning,
    )
    def list_calibratables(self):
        return {
            channel.path: calibration_info(channel.is_calibrated())
            for channel in self.channels.values()
        }

    @property
    def path(self):
        return qct_path.PhysicalChannelGroups_Path_Abs + qct_path.Separator + self.uid
