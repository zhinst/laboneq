# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""The controller's interface to the instruments of one backend.

Each backend plugin registers one `ControllerBackend` implementation under its
backend name. The controller instantiates the one registered for the backend of
its device setup. All controllers for one device setup share the
`SystemMonitor` that the registered class creates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from laboneq._backend_plugin import resolve_backend
from laboneq.controller.utilities.exception import LabOneQControllerException

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from laboneq.controller.backend_runtime_state import BackendRuntimeState
    from laboneq.controller.devices.device_utils import NodeCollector
    from laboneq.controller.near_time_replacement import NearTimeReplacements
    from laboneq.controller.recipe_processor import RecipeData
    from laboneq.controller.results import ResultsBuilder
    from laboneq.controller.versioning import SetupCaps
    from laboneq.data.nt_step_key import NtStepKey
    from laboneq.data.scheduled_experiment import ScheduledExperiment
    from laboneq.data.setup_descriptions import SetupDescription
    from laboneq.dsl.device.device_setup import DeviceSetup


@dataclass
class ChunkSubmission:
    """Outcome of submitting one chunk of a near-time step, or all of its chunks."""

    # None if the step is not chunked, or if the outcome covers all its chunks.
    chunk_index: int | None
    # Why the submission failed, if it did.
    error: Exception | None = None
    # The backend's own state for reading the chunk's results. None if nothing
    # reached the instruments, so no results are awaited.
    handle: Any = None


@dataclass
class StepSubmission:
    """Outcome of submitting one near-time step."""

    nt_step: NtStepKey
    chunks: list[ChunkSubmission] = field(default_factory=list)

    @property
    def anything_submitted(self) -> bool:
        return any(chunk.handle is not None for chunk in self.chunks)

    @classmethod
    def not_submitted(cls, nt_step: NtStepKey, error: Exception) -> StepSubmission:
        return cls(nt_step, [ChunkSubmission(None, error=error)])


class SystemMonitor(ABC):
    """Follows the state of the instruments of one device setup.

    Every controller of the device setup shares one monitor, so that the
    instruments are watched once however many controllers drive them.
    """

    @property
    @abstractmethod
    def not_ready_reason(self) -> str | None:
        """Why the instruments cannot run experiments now, or None if they can.

        Valid once `connect` returns. If `connect` raised, gives its error.
        """

    @property
    @abstractmethod
    def setup_description(self) -> SetupDescription | None:
        """Setup description fetched from the instruments, if any."""

    @property
    @abstractmethod
    def setup_description_generation(self) -> int:
        """Changes whenever a fetched setup description differs from the one before.

        An experiment compiled before a change may not match the instruments.
        """

    @abstractmethod
    async def connect(self, do_emulation: bool, timeout_s: float | None):
        """Starts watching the instruments."""

    @abstractmethod
    async def disconnect(self):
        """Stops watching the instruments."""

    @abstractmethod
    async def ensure_setup_description(self):
        """Raises `HardwareNotReadyError` unless the instruments can run experiments.

        Also raises if the monitor has no current setup description.
        """


class StatelessSystemMonitor(SystemMonitor):
    """A monitor for instruments whose state only a backend instance follows.

    Reports them as ready, without a setup description.
    """

    @property
    def not_ready_reason(self) -> str | None:
        return None

    @property
    def setup_description(self) -> SetupDescription | None:
        return None

    @property
    def setup_description_generation(self) -> int:
        return 0

    async def connect(self, do_emulation: bool, timeout_s: float | None):
        return

    async def disconnect(self):
        return

    async def ensure_setup_description(self):
        return


class ControllerBackend(ABC):
    """Drives the instruments of one device setup."""

    # Whether several instances can run experiments on the same instruments at
    # the same time.
    supports_concurrent_experiments: ClassVar[bool] = False

    @staticmethod
    def create_system_monitor(device_setup: DeviceSetup) -> SystemMonitor:
        """Creates the monitor that the controllers for `device_setup` share."""
        return StatelessSystemMonitor()

    @abstractmethod
    def __init__(
        self,
        device_setup: DeviceSetup,
        setup_caps: SetupCaps,
        ignore_version_mismatch: bool,
    ): ...

    @property
    @abstractmethod
    def device_setup_fingerprint(self) -> str:
        """Fingerprint of the device setup.

        A compiled experiment runs only if its fingerprint matches this one.
        """

    @property
    @abstractmethod
    def not_ready_reason(self) -> str | None:
        """Why this instance cannot run experiments now, or None if it can.

        Covers the connection of this instance. The `SystemMonitor` reports the
        state of the instruments. Valid once `connect` returns.
        """

    @abstractmethod
    async def connect(
        self,
        do_emulation: bool,
        reset_devices: bool,
        disable_runtime_checks: bool,
        timeout_s: float | None,
    ):
        """Connects to the instruments and brings them to an idle state."""

    @abstractmethod
    async def disconnect(self):
        """Disconnects from the instruments."""

    @abstractmethod
    async def disable_outputs(
        self,
        device_uids: list[str] | None,
        logical_signals: list[str] | None,
        unused_only: bool,
    ):
        """Disables the outputs of the given devices or logical signals."""

    @abstractmethod
    def pre_process(
        self,
        scheduled_experiment: ScheduledExperiment,
        coprocessor_payload_overrides: dict[str, bytes],
    ) -> RecipeData:
        """Prepares a compiled experiment for execution."""

    @abstractmethod
    def create_backend_runtime_state(
        self, recipe_data: RecipeData
    ) -> BackendRuntimeState | None:
        """Creates the state the backend keeps across the near-time steps of a run."""

    @abstractmethod
    def experiment(self, recipe_data: RecipeData) -> AbstractAsyncContextManager[None]:
        """Returns a context spanning one experiment run.

        The run starts before the first near-time step and ends once all
        results are collected.
        """

    @abstractmethod
    async def prepare_nt_step(
        self,
        recipe_data: RecipeData,
        nt_step: NtStepKey,
        user_set_nodes: NodeCollector,
        replacements: NearTimeReplacements,
    ):
        """Configures the instruments and uploads the artifacts for a near-time step."""

    @abstractmethod
    async def execute_nt_step(
        self,
        recipe_data: RecipeData,
        nt_step: NtStepKey,
        timeout_s: float,
    ) -> StepSubmission:
        """Submits the near-time step to the instruments.

        Returns what reached the instruments, per chunk or for all chunks at once.
        Reports a failure confined to the step in the returned outcome, and raises
        any other failure.
        """

    @abstractmethod
    async def after_nt_step(self):
        """Raises if the instruments report errors after a near-time step."""

    @abstractmethod
    async def read_results(
        self,
        recipe_data: RecipeData,
        step_submission: StepSubmission,
        results_builder: ResultsBuilder,
    ):
        """Reads the results of the submitted chunks into `results_builder`.

        Records the errors of reading. Raises only for a problem with the whole step.
        """

    @abstractmethod
    async def process_step_results(
        self,
        recipe_data: RecipeData,
        results_builder: ResultsBuilder,
        backend_runtime_state: BackendRuntimeState | None,
        nt_step: NtStepKey | None,
    ):
        """Processes the results of a near-time step, or of the run if `nt_step` is None."""


_registered_backends: dict[str, type[ControllerBackend]] = {}


def register_controller_backend(backend: str, cls: type[ControllerBackend]) -> None:
    """Registers `cls` as the controller backend for setups of `backend`."""
    registered = _registered_backends.get(backend)
    if registered is not None and registered is not cls:
        raise ValueError(
            f"Backend {backend!r} already has the controller backend "
            f"{registered.__module__}.{registered.__qualname__}."
        )
    _registered_backends[backend] = cls


def create_system_monitor(device_setup: DeviceSetup) -> SystemMonitor:
    """Creates the system monitor of the controller backend for `device_setup`."""
    return _registered_backend(device_setup).create_system_monitor(device_setup)


def create_controller_backend(
    device_setup: DeviceSetup,
    setup_caps: SetupCaps,
    ignore_version_mismatch: bool,
) -> ControllerBackend:
    """Creates the controller backend registered for the backend of `device_setup`."""
    return _registered_backend(device_setup)(
        device_setup=device_setup,
        setup_caps=setup_caps,
        ignore_version_mismatch=ignore_version_mismatch,
    )


def _registered_backend(device_setup: DeviceSetup) -> type[ControllerBackend]:
    backend = resolve_backend(device_setup)
    cls = _registered_backends.get(backend)
    if cls is None:
        registered = ", ".join(sorted(_registered_backends)) or "none"
        raise LabOneQControllerException(
            f"No controller backend registered for backend {backend!r}. "
            f"Registered: {registered}."
        )
    return cls
