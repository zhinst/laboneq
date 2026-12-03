# Copyright 2022 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import attrs
from typing_extensions import deprecated

from laboneq.core.utilities.dsl_dataclass_decorator import classformatter
from laboneq.dsl.calibration import SignalCalibration
from laboneq.dsl.calibration._calibration_info import calibration_info
from laboneq.dsl.calibration.physical_channel_calibration import (
    PhysicalChannelCalibration,
)

if TYPE_CHECKING:
    from laboneq.core.types.enums import PhysicalChannelType

PHYSICAL_CHANNEL_CALIBRATION_FIELDS = tuple(
    attrs.fields_dict(PhysicalChannelCalibration).keys()
)


def _physical_calibration_to_signal_calibration(
    value: PhysicalChannelCalibration | SignalCalibration | None,
) -> SignalCalibration | None:
    if isinstance(value, SignalCalibration):
        return value
    elif value is None:
        return None

    cal = SignalCalibration(
        **attrs.asdict(
            value,
            recurse=False,
        )
    )
    return cal


@classformatter
@attrs.define(repr=False, slots=False)
class PhysicalChannel:
    #: Unique identifier. Typically of the form
    # ``<device uid>/<channel name>``.
    uid: str

    #: The name of the channel, == <channel name>.
    # Computed from the HW channel ids like:
    # [SIGOUTS/0, SIGOUTS/1] -> "sigouts_0_1"
    # [SIGOUTS/2] -> "sigouts_2"
    name: str | None = None

    #: The type of the channel.
    type: PhysicalChannelType | None = None

    #: Logical path to the channel. Typically of the form
    # ``/<device uid>/<channel name>``.
    path: str | None = None
    # TODO: Make the calibration type `PhysicalChannelCalibration`
    calibration: SignalCalibration | None = attrs.field(
        default=None,
        converter=_physical_calibration_to_signal_calibration,
        on_setattr=lambda self, attr, value: self._set_calibration(attr, value),
    )

    def _set_calibration(self, attr, value):
        return value

    def __repr__(self):
        field_values = []
        for field in attrs.fields(PhysicalChannel):
            value = getattr(self, field.name)
            if field.name == "calibration":
                field_values.append(f"calibration={value!r}")
            else:
                field_values.append(f"{field.name}={value!r}")
        return f"{self.__class__.__name__}({', '.join(field_values)})"

    def __rich_repr__(self):
        for field in attrs.fields(PhysicalChannel):
            value = getattr(self, field.name)
            if field.name == "calibration":
                yield "calibration", value
            else:
                yield f"{field.name}", value

    def __hash__(self):
        # By default, dataclass does not generate a __hash__() method for
        # PhysicalChannel, because it is mutable, and thus cannot safely be used as a
        # key in a dict (the hash might change while it is stored). Assuming that both
        # the uid and the path are indeed unique and permanent (at least among those
        # instances used as keys in a dict), we can use this implementation safely.
        return hash((self.uid, self.path))

    def is_calibrated(self):
        return self.calibration is not None

    @deprecated(
        "`PhysicalChannel.create_info()` is deprecated."
        " Use `PhysicalChannel.is_calibrated()` instead.",
        category=FutureWarning,
    )
    def create_info(self) -> dict:
        """Return the `SignalCalibration` class path and whether the channel is calibrated."""
        return calibration_info(self.is_calibrated())

    def reset_calibration(self):
        self.calibration = None
