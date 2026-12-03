# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from laboneq.controller.constants import READY_TIMEOUT_S

if TYPE_CHECKING:
    from laboneq.controller.api.commons import SubmissionHandle
    from laboneq.controller.controller_core import SubmissionStatus
    from laboneq.core.types.compiled_experiment import CompiledExperiment
    from laboneq.data.instrument_topology import InstrumentTopology
    from laboneq.dsl.device.device_setup import DeviceSetup
    from laboneq.dsl.result.results import Results


class AsyncControllerAPI(ABC):
    """Abstract base class defining the controller API for experiment management."""

    @abstractmethod
    async def aclose(self):
        """Shut down the controller and release all resources."""

    @abstractmethod
    async def get_default_devicesetup(self) -> DeviceSetup:
        """Retrieve the device setup describing the hardware the controller is connected to."""

    @abstractmethod
    async def get_instrument_topology(self) -> InstrumentTopology | None:
        """Retrieve the instrument topology describing the hardware layout.

        Returns None if no instrument topology is configured.

        Raises:
            HardwareNotReadyError: The hardware cannot run experiments now.
        """

    @abstractmethod
    async def get_not_ready_reason(self) -> str | None:
        """Return why the controller cannot run experiments now, or None if it can."""

    @abstractmethod
    async def wait_until_ready(self, timeout_s: float = READY_TIMEOUT_S):
        """Return once the controller can run experiments.

        Raises:
            HardwareNotReadyError: The controller still cannot run experiments
                after `timeout_s`. The message gives the last reason.
        """

    @abstractmethod
    async def disable_outputs(
        self,
        device_uids: list[str] | None = None,
        logical_signals: list[str] | None = None,
        unused_only: bool = False,
    ):
        """Disable the outputs of the given logical signals or instruments.

        Without logical signals, disables every output of the given instruments,
        or of all instruments if none are given. With `unused_only`, keeps the
        outputs that a logical signal uses. Logical signals exclude instruments
        and `unused_only`.
        """

    @abstractmethod
    async def submit_experiment(
        self,
        compiled_experiment: CompiledExperiment,
        handle: SubmissionHandle | None = None,
    ) -> SubmissionHandle:
        """Submit an experiment for execution and return a handle.

        The experiment runs with the coprocessor payloads attached to
        *compiled_experiment*.

        The handle is returned immediately and can be used to track the submission status.
        Optional unique handle can be provided to track the submission. If not provided, a new handle is generated.

        Raises:
            HardwareNotReadyError: The hardware cannot run experiments now.
            InvalidCallbackArgumentsError: A near-time callback that runs on the
                client is called with arguments that are not JSON-serializable.
        """

    @abstractmethod
    async def wait_for_experiment(self, handle: SubmissionHandle):
        """Wait for the experiment submission to complete."""

    @abstractmethod
    async def get_experiment_status(self, handle: SubmissionHandle) -> SubmissionStatus:
        """Retrieve the current status of an experiment submission."""

    @abstractmethod
    async def get_experiment(self, handle: SubmissionHandle) -> Results:
        """Retrieve the results of a completed experiment.

        Blocks until the experiment is complete. On already completed experiments,
        the results are returned immediately.
        """

    @abstractmethod
    async def get_experiment_results(self, handle: SubmissionHandle) -> Results:
        """Retrieve the current results of an experiment.

        Returns immediately. The results are partial while the experiment runs.
        """

    # TODO(2K): Streaming of the running experiment results

    @abstractmethod
    async def cancel_experiment(self, handle: SubmissionHandle):
        """Cancel an experiment submission, and return once it has ended.

        Drop a queued submission, and stop a running one. Either ends with an
        execution error. Leave a submission that has ended as it is. The handle
        stays valid, and the results stay readable.
        """

    @abstractmethod
    async def close_submission(self, handle: SubmissionHandle):
        """Cancel the submission like `cancel_experiment`, and release it at once.

        A running submission goes on stopping in the background. The handle
        becomes invalid.
        """
