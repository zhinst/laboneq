# Copyright 2022 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""A container for calibration items."""

from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView, ValuesView
from typing import Any

import attrs

from laboneq.core.utilities.attrs_helpers import validated_field
from laboneq.core.utilities.dsl_dataclass_decorator import classformatter
from laboneq.dsl.calibration.signal_calibration import SignalCalibration


def _sanitize_key(key: Any) -> str:
    try:
        return key.path  # @IgnoreException
    except AttributeError as error:
        if not isinstance(key, str):
            raise TypeError("Key must be a string.") from error
        return key


def _calibration_items_converter(
    value: dict[str, SignalCalibration],
) -> dict[str, SignalCalibration]:
    if isinstance(value, dict):
        return {_sanitize_key(k): v for k, v in value.items()}
    return value  # allow the type validation to raise an exception


@classformatter
@attrs.define(slots=False)
class Calibration:
    """Calibration object containing a dictionary of
    [SignalCalibration][laboneq.dsl.calibration.SignalCalibration]s.

    Attributes:
        calibration_items:
            mapping from the path of a logical signal or physical channel,
            or the UID of an experiment signal, to its
            [SignalCalibration][laboneq.dsl.calibration.SignalCalibration].

    !!! version-changed "Changed in version 26.1.0"

        The types of the attributes are now validated when a `Calibration` instance is
        created or when an attribute is set. A `TypeError` is raised if the type of the
        supplied value is incorrect.
    """

    calibration_items: dict[str, SignalCalibration] = validated_field(
        factory=dict, converter=_calibration_items_converter
    )

    def get(self, key) -> SignalCalibration | None:
        return self.calibration_items.get(_sanitize_key(key))

    def __getitem__(self, key) -> SignalCalibration:
        return self.calibration_items[_sanitize_key(key)]

    def __setitem__(self, key, value: SignalCalibration):
        self.calibration_items[_sanitize_key(key)] = value

    def __delitem__(self, key):
        del self.calibration_items[_sanitize_key(key)]

    def __iter__(self) -> Iterator[str]:
        return iter(self.calibration_items)

    def __len__(self) -> int:
        return len(self.calibration_items)

    def items(self) -> ItemsView[str, SignalCalibration]:
        """Return an iterator over calibration items.

        Returns:
            items (ItemsView[str, SignalCalibration]):
                An iterator over tuples of UIDs and calibration items.
        """
        return self.calibration_items.items()

    def keys(self) -> KeysView[str]:
        """Returns an iterator over calibration UIDs.

        Returns:
            keys (KeysView[str]):
                An iterator over UIDs.
        """
        return self.calibration_items.keys()

    def values(self) -> ValuesView[SignalCalibration]:
        """Returns an iterator over calibration items.

        Returns:
            values (ValuesView[SignalCalibration]):
                An iterator over calibration items.
        """
        return self.calibration_items.values()
