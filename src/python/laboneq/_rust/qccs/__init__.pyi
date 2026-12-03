# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from typing import Self

class Prng:
    """Software model of the PRNG on HDAWG and SHFSG.

    The constructor, `set_seed` and `set_range` raise `ValueError` when the
    seed is outside [1, 65535], a bound is outside [0, 65534], or `lower`
    exceeds `upper`.
    """

    def __init__(
        self, seed: int = 0xACE1, lower: int = 0, upper: int = 0xFFFE
    ) -> None: ...
    def set_seed(self, seed: int) -> None:
        """Restarts the sequence from `seed`, as `setPRNGSeed` does on the instrument."""
    def set_range(self, lower: int | None = None, upper: int | None = None) -> None:
        """Sets the range of the generated numbers, as `setPRNGRange` does on the instrument.

        A bound left as `None` keeps its value. The sequence continues from its
        current state.
        """
    def __iter__(self) -> Self: ...
    def __next__(self) -> int: ...
