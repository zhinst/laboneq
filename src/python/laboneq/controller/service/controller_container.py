# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""Controller container for the remote controller service.

Manages the controller behind the service: connecting once at startup, queuing
its clients' experiments, and cleaning up.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import uuid as _uuid_mod
from functools import cached_property
from typing import TYPE_CHECKING, Any, TypedDict

from laboneq._backend_plugin import resolve_backend
from laboneq.controller.api.async_local_controller import AsyncLocalController
from laboneq.controller.api.commons import SubmissionHandle
from laboneq.controller.callback_channel import CallbackChannel
from laboneq.controller.constants import CALLBACK_CHANNEL_ABSENCE_TIMEOUT_S
from laboneq.controller.recipe_processor import collect_neartime_calls
from laboneq.controller.utilities.exception import LabOneQControllerException

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from laboneq.controller.api.controller_api import SubmissionStatus
    from laboneq.data.instrument_topology import InstrumentTopology
    from laboneq.data.scheduled_experiment import ScheduledExperiment
    from laboneq.dsl.device import DeviceSetup
    from laboneq.dsl.result.results import Results

logger = logging.getLogger(__name__)

# Sentinel for "no fingerprint available" (device setup has no setup_description).
_NO_FINGERPRINT = None


def load_callbacks_from_module(module_path: str) -> dict[str, Callable[..., Any]]:
    """Load callback functions from a Python module.

    If the module defines a ``__callbacks__`` list, only those names are
    registered.  Otherwise all public *functions* (not classes or modules)
    defined in the file are registered.

    Args:
        module_path: Path to the Python module file.

    Returns:
        Dictionary mapping callback names to functions.
    """
    spec = importlib.util.spec_from_file_location("user_callbacks", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {module_path}")

    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Explicit list takes priority — register exactly those names.
    explicit_list: list[str] | None = getattr(module, "__callbacks__", None)
    if explicit_list is not None:
        callbacks: dict[str, Callable[..., Any]] = {}
        for name in explicit_list:
            obj = getattr(module, name, None)
            if obj is None or not callable(obj):
                raise ImportError(
                    f"__callbacks__ lists {name!r} but it is not a callable "
                    f"attribute of {module_path}"
                )
            callbacks[name] = obj
            logger.info("Registered callback: %s", name)
        return callbacks

    # Fallback: register public functions defined in the module itself
    # (skip imports, classes, and modules).
    callbacks = {}
    for name in dir(module):
        if name.startswith("_"):
            continue
        obj = getattr(module, name)
        if inspect.isfunction(obj) and obj.__module__ == module.__name__:
            callbacks[name] = obj
            logger.info("Registered callback: %s", name)

    return callbacks


# ---------------------------------------------------------------------------
# Internal state helpers
# ---------------------------------------------------------------------------


class CallbackInfoDict(TypedDict):
    """Typed dictionary for callback introspection data."""

    signature: str
    docstring: str | None


# ---------------------------------------------------------------------------
# Auto-discovery helpers
# ---------------------------------------------------------------------------


def _build_scm_address(host: str, port: str) -> str:
    """Build an ``http://host:port`` URL from bare *host* and *port*.

    Brackets IPv6 addresses for valid URL syntax.
    """
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}" if port else f"http://{host}"


def _apply_dataserver(
    device_setup: DeviceSetup, dataserver: tuple[str, str] | None
) -> None:
    """Override the LabOne dataserver entries of *device_setup* with *dataserver*.

    Classic (QCCS / Gen 2) setups reference a dataserver by UID, with the
    host/port stored on the :class:`DataServer` entry — this overrides them.
    Gen 4 / ZQCS setups carry the SCM address on the instrument itself.

    No-op when no dataserver was configured on the service.
    """
    from laboneq.dsl.device.instruments.zqcs import ZQCS

    if dataserver is None:
        return
    host, port = dataserver
    for server in device_setup.servers.values():
        server.host = host
        server.port = port
    scm_address = _build_scm_address(host, port)
    for instrument in device_setup.instruments:
        if isinstance(instrument, ZQCS):
            instrument.address = scm_address


def _auto_create_device_setup(dataserver: tuple[str, str]) -> DeviceSetup:
    """Create a minimal DeviceSetup from a dataserver (SCM) address.

    When ``--devicesetup`` is not provided, the ``--dataserver`` argument is
    assumed to be the SCM HTTP address.  We only need a single
    ``ZQCS`` instrument pointing to it; the controller
    discovers all hardware properties during connection.

    Args:
        dataserver: ``(host, port)`` tuple from the CLI.  The host may already
            be a full ``http://`` URL; if not, the ``http://`` scheme is
            prepended.

    Returns:
        A :class:`~laboneq.dsl.device.DeviceSetup` ready for connection.
    """
    from laboneq.dsl.device import DeviceSetup
    from laboneq.dsl.device.instruments.zqcs import ZQCS

    address = _build_scm_address(*dataserver)
    setup = DeviceSetup(uid="auto-discovered")
    setup.add_dataserver(host="localhost", port=-1)  # placeholder; not used by SCM
    setup.add_instruments(ZQCS("device", address=address))
    return setup


def _build_device_setup_from_topology(
    instrument_topology: InstrumentTopology,
) -> DeviceSetup:
    """Build a :class:`DeviceSetup` from an :class:`InstrumentTopology`.

    Lets ``--instrumenttopology`` (or its equivalent ``create()`` argument)
    stand in for an explicit ``device_setup``, including in emulation mode.
    """
    from laboneq.dsl.device import DeviceSetup

    return DeviceSetup.from_instrument_topology(instrument_topology)


# ---------------------------------------------------------------------------
# ControllerContainer
# ---------------------------------------------------------------------------


_CREATE_TOKEN: Any = object()


class ControllerContainer:
    """Manages the controller of the remote service and queues its clients' experiments.

    Experiments submitted under one client id run one after another in
    submission order, and the queues of different client ids take turns.
    Experiments of different client ids run at the same time, up to the
    `max_concurrent_experiments` passed to :meth:`create`. Experiments without a
    client id share one queue.

    Construct via :meth:`create` — the classmethod performs the hardware
    connection and returns a ready-to-use container.  Direct instantiation
    raises :class:`RuntimeError`.
    """

    def __init__(
        self,
        *,
        _token: Any = None,
        controller: AsyncLocalController,
        device_setup: DeviceSetup,
        channel_absence_timeout_s: float = CALLBACK_CHANNEL_ABSENCE_TIMEOUT_S,
    ) -> None:
        if _token is not _CREATE_TOKEN:
            raise RuntimeError(
                "ControllerContainer must be constructed via "
                "ControllerContainer.create(...)."
            )
        self._controller = controller
        self._device_setup = device_setup
        self._channel_absence_timeout_s = channel_absence_timeout_s

    @classmethod
    async def create(
        cls,
        *,
        neartime_callbacks: dict[str, Callable[..., Any]] | None = None,
        device_setup: DeviceSetup | None = None,
        dataserver: tuple[str, str] | None = None,
        do_emulation: bool = False,
        reset_devices: bool = False,
        instrument_topology: InstrumentTopology | None = None,
        channel_absence_timeout_s: float = CALLBACK_CHANNEL_ABSENCE_TIMEOUT_S,
        max_concurrent_experiments: int = 1,
    ) -> ControllerContainer:
        """Connect to hardware and return a ready-to-use container.

        If the connection fails, returns the container with an unconnected
        `AsyncLocalController`, which reports the failure through
        `get_not_ready_reason`.
        Under emulation, a failed connection raises.

        Argument combinations:

        - ``device_setup`` alone — use the setup as-is (addresses from its
          ``servers`` dict, or on the instrument for ZQCS).
        - ``dataserver`` alone — Gen 4 auto-discovery: build a new ZQCS
          setup pointing at *dataserver*, fetch the setup description blob
          from the SCM on connect.
        - ``device_setup`` + ``dataserver`` — Gen 2 override: replace the
          dataserver entries on the setup with *dataserver*.
        - ``instrument_topology`` alone (no ``device_setup``) — build the
          ``device_setup`` from the topology.
        - ``do_emulation`` requires an explicit ``device_setup`` or
          ``instrument_topology`` (falls back to ``device_setup`` if both are
          given).

        Args:
            neartime_callbacks: Pre-registered near-time callbacks.
            device_setup: Explicit :class:`DeviceSetup`.
            dataserver: ``(host, port)`` of the hardware server.
            do_emulation: Run in emulation mode (no real hardware).
            reset_devices: Reset hardware on connect.
            instrument_topology: Instrument topology to build ``device_setup``
                from when *device_setup* is not given.
            channel_absence_timeout_s: Fail a run whose client callback
                channel stays detached longer than this many seconds.
            max_concurrent_experiments: How many experiments run at the same
                time, each over its own connection to the instruments. Above 1,
                the callbacks in *neartime_callbacks* can run for several
                experiments at once, as `laboneq.controller.service` describes.

        Raises:
            ValueError: Invalid combination of *device_setup*, *dataserver*,
                and *do_emulation*.
            LabOneQControllerException: The connection failed under emulation.
            Exception: Any failure from the controller factory.
        """
        if do_emulation and device_setup is None and instrument_topology is None:
            raise ValueError(
                "do_emulation requires an explicit device_setup or instrument_topology "
                "(the system description cannot be auto-discovered without hardware)."
            )
        if device_setup is None:
            if instrument_topology is not None:
                device_setup = _build_device_setup_from_topology(instrument_topology)
            elif dataserver is not None:
                device_setup = _auto_create_device_setup(dataserver)
            else:
                raise ValueError(
                    "Provide either device_setup, instrument_topology, or dataserver."
                )
        else:
            # Gen 2 setups reference a LabOne dataserver by UID; when the
            # caller supplies one, override the stored addresses with it.
            _apply_dataserver(device_setup, dataserver)

        controller = await cls._create_controller(
            device_setup=device_setup,
            neartime_callbacks=neartime_callbacks,
            do_emulation=do_emulation,
            ignore_version_mismatch=False,
            reset_devices=reset_devices,
            disable_runtime_checks=True,
            timeout=None,
            instrument_topology=instrument_topology,
            max_concurrent_experiments=max_concurrent_experiments,
        )
        not_ready_reason = await controller.get_not_ready_reason()
        if not_ready_reason is None:
            logger.info(
                "Connected to hardware (emulation=%s, reset_devices=%s)",
                do_emulation,
                reset_devices,
            )
        elif do_emulation:
            # Emulation connects to nothing, so its failure is a configuration error.
            await controller.aclose()
            raise LabOneQControllerException(not_ready_reason)
        return cls(
            _token=_CREATE_TOKEN,
            controller=controller,
            device_setup=device_setup,
            channel_absence_timeout_s=channel_absence_timeout_s,
        )

    async def aclose(self, timeout_s: float | None = None) -> None:
        """Disconnect from the instruments.

        Drops the queued experiments. Waits up to `timeout_s` seconds, or without
        limit if None, for the running experiments to end, and stops those that
        have not. Waits for each running synchronous near-time callback to
        return, regardless of `timeout_s`. If cancelled, stops the running
        experiments at once, waits for the shutdown despite further
        cancellations, and re-raises the cancellation. Waits up to `timeout_s`
        seconds after the first cancellation, or without limit if None. If the
        shutdown has not completed by then, logs a warning and leaves it
        running in the background. Cancelling the background shutdown, as
        `asyncio.run` does once its coroutine has ended, can leave the
        instruments connected.
        """
        await self._controller.aclose(timeout_s)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    async def _create_controller(
        device_setup: DeviceSetup,
        neartime_callbacks: dict[str, Callable[..., Any]] | None,
        do_emulation: bool,
        ignore_version_mismatch: bool,
        reset_devices: bool,
        disable_runtime_checks: bool,
        timeout: float | None,
        instrument_topology: InstrumentTopology | None = None,
        max_concurrent_experiments: int = 1,
    ) -> AsyncLocalController:
        """Default factory: convert the device setup and connect to hardware."""
        return await AsyncLocalController.create(
            device_setup=device_setup,
            neartime_callbacks=neartime_callbacks,
            do_emulation=do_emulation,
            ignore_version_mismatch=ignore_version_mismatch,
            reset_devices=reset_devices,
            disable_runtime_checks=disable_runtime_checks,
            timeout_s=timeout,
            instrument_topology=instrument_topology,
            max_concurrent_experiments=max_concurrent_experiments,
        )

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def device_setup(self) -> DeviceSetup:
        """Return the server's device setup."""
        return self._device_setup

    @cached_property
    def backend(self) -> str:
        """The name of the backend that runs the server's device setup."""
        return resolve_backend(self._device_setup)

    async def get_not_ready_reason(self) -> str | None:
        """Return why the hardware cannot run experiments now, or None if it can."""
        return await self._controller.get_not_ready_reason()

    async def get_instrument_topology(self) -> InstrumentTopology | None:
        """Return the server's instrument topology, or None if not configured.

        Raises:
            HardwareNotReadyError: The hardware cannot run experiments now.
        """
        return await self._controller.get_instrument_topology()

    @property
    def registered_callback_names(self) -> list[str]:
        """Names of registered near-time callbacks."""
        return list(self._controller.neartime_callbacks.keys())

    @property
    def registered_callback_info(self) -> dict[str, CallbackInfoDict]:
        """Registered near-time callbacks with their signatures and docstrings."""
        return {
            name: {
                "signature": str(inspect.signature(func)),
                "docstring": inspect.getdoc(func),
            }
            for name, func in self._controller.neartime_callbacks.items()
        }

    # ------------------------------------------------------------------
    # Main operations
    # ------------------------------------------------------------------

    async def submit_experiment(
        self,
        experiment_id: int,
        scheduled_experiment: ScheduledExperiment,
        coprocessor_payload_overrides: dict[str, bytes] | None = None,
        client_id: str | None = None,
    ) -> list[str]:
        """Accept an experiment for execution.

        An experiment referencing near-time callbacks that are not registered on
        the controller service gets a :class:`CallbackChannel` to dispatch them
        to the client; its run starts only once the client has attached to the
        callback WebSocket.

        Args:
            experiment_id: Client-supplied UUID for this experiment.
            scheduled_experiment: The experiment to run.
            coprocessor_payload_overrides: Payloads keyed by
                the coprocessor label declared in the experiment.
            client_id: Id of the submitting client, or None if it sends none.
                Selects the queue the experiment waits in.

        Returns:
            The sorted names of the callbacks dispatched to the client.

        Raises:
            HardwareNotReadyError: The hardware cannot run experiments now.
            InvalidCallbackArgumentsError: A callback dispatched to the client
                is called with arguments that are not JSON-serializable.
            LabOneQControllerException: an error occurs during submission.
        """
        client_names: set[str] = set()
        callback_channel = None
        if scheduled_experiment.execution is not None:
            calls = collect_neartime_calls(scheduled_experiment.execution)
            client_names = {name for name, _ in calls} - set(
                self._controller.neartime_callbacks
            )
            if client_names:
                uuid_str = str(_uuid_mod.UUID(int=experiment_id))
                callback_channel = CallbackChannel(
                    results_url=f"/v1/experiments/{uuid_str}/results",
                    absence_timeout_s=self._channel_absence_timeout_s,
                )
        await self._controller.submit_scheduled_experiment(
            scheduled_experiment,
            queue_id=client_id,
            handle=SubmissionHandle(id=experiment_id),
            callback_channel=callback_channel,
            coprocessor_payload_overrides=coprocessor_payload_overrides,
        )
        logger.info("Submitted experiment %s", experiment_id)
        return sorted(client_names)

    async def get_callback_channel(self, experiment_id: int) -> CallbackChannel | None:
        """The client callback channel for *experiment_id*, if any.

        Returns None when the experiment has no client callbacks, that is, when
        every near-time callback it uses is registered on the service.

        Raises:
            LabOneQControllerException: Unknown experiment id.
        """
        return await self._controller.get_callback_channel(
            SubmissionHandle(id=experiment_id)
        )

    async def get_submission_status(self, experiment_id: int) -> SubmissionStatus:
        """Return ``status`` for *experiment_id*."""
        return await self._controller.get_experiment_status(
            SubmissionHandle(id=experiment_id)
        )

    async def get_submission_results(self, experiment_id: int) -> Results:
        """Current (possibly partial) results for *experiment_id*."""
        return await self._controller.get_experiment_results(
            SubmissionHandle(id=experiment_id)
        )

    async def cancel_experiment(self, experiment_id: int) -> None:
        """Drop a queued experiment or stop a running one, and return once it has ended.

        Either ends with an execution error. Leave an experiment that has ended
        as it is. Keep the experiment and its results.

        Raises:
            LabOneQControllerException: Unknown experiment id.
        """
        await self._controller.cancel_experiment(SubmissionHandle(id=experiment_id))
        logger.info("Cancelled experiment %s", experiment_id)

    async def close_experiment(self, experiment_id: int) -> None:
        """Cancel the experiment like `cancel_experiment`, and release it at once.

        A running experiment goes on stopping in the background.

        Raises:
            LabOneQControllerException: Unknown experiment id.
        """
        await self._controller.close_submission(SubmissionHandle(id=experiment_id))
        logger.info("Closed experiment %s", experiment_id)
