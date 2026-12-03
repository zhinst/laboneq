# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from laboneq.controller.api.commons import SubmissionRegistry, to_results
from laboneq.controller.controller_backend import create_system_monitor
from laboneq.controller.controller_core import ControllerCore
from laboneq.controller.queue_runner import QueueRunner
from laboneq.controller.round_robin_queues import DropReason, RoundRobinQueues
from laboneq.controller.utilities.exception import (
    HardwareNotReadyError,
    LabOneQControllerException,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence

    from laboneq.controller.api.commons import SubmissionHandle
    from laboneq.controller.callback_channel import CallbackChannel
    from laboneq.controller.controller_backend import SystemMonitor
    from laboneq.controller.controller_core import (
        ControllerSubmission,
        SubmissionStatus,
    )
    from laboneq.data.instrument_topology import InstrumentTopology
    from laboneq.data.scheduled_experiment import ScheduledExperiment
    from laboneq.dsl.device import DeviceSetup
    from laboneq.dsl.result.results import Results

_logger = logging.getLogger(__name__)


class ExperimentDispatcher:
    """Owns a pool of `ControllerCore`s and runs queued experiments on them.

    Each core has its own connection to the instruments and runs one experiment
    at a time, so the pool runs as many experiments at once as it has cores.
    Each queue runs its experiments one after another in submission order, and
    the queues take turns for the free cores. A core can take the next
    experiment of a queue while it still reads the results of the previous
    one. Until every experiment of a queue that a core took has ended, only
    that core takes experiments from the queue, so the instruments receive
    the experiments of a queue in submission order. An experiment with a callback
    channel waits at the front of its queue until the client attaches to the
    channel, while the other queues keep running. If the client stays detached
    for the absence timeout of the channel, the experiment ends with an
    execution error.

    An experiment stays in its queue until a core that can run experiments
    takes it. While no core can, for example while the instruments are not
    ready, the experiments wait in their queues without a time limit.

    With several cores, the callbacks in `neartime_callbacks` can run for
    several experiments at once, as `laboneq.controller.service` describes.
    The async callbacks of all experiments run on the event loop of the
    dispatcher.
    """

    # Delay between successive readiness checks while waiting for a core.
    _READY_POLL_INTERVAL_S: float = 0.1

    @classmethod
    def create(
        cls,
        device_setup: DeviceSetup,
        ignore_version_mismatch: bool,
        neartime_callbacks: dict[str, Callable],
        max_concurrent_experiments: int = 1,
    ) -> ExperimentDispatcher:
        """Creates a dispatcher with `max_concurrent_experiments` unconnected cores.

        The cores share one `SystemMonitor` of the instruments. Raises
        `LabOneQControllerException` if `max_concurrent_experiments` is above 1
        and the instruments of `device_setup` run one experiment at a time.
        """
        if max_concurrent_experiments < 1:
            raise ValueError(
                f"max_concurrent_experiments must be at least 1, got "
                f"{max_concurrent_experiments}"
            )
        system_monitor = create_system_monitor(device_setup)
        cores = [
            ControllerCore(
                device_setup=device_setup,
                ignore_version_mismatch=ignore_version_mismatch,
                neartime_callbacks=neartime_callbacks,
                system_monitor=system_monitor,
            )
            for _ in range(max_concurrent_experiments)
        ]
        return cls(cores, device_setup, system_monitor)

    def __init__(
        self,
        cores: Sequence[ControllerCore],
        device_setup: DeviceSetup,
        system_monitor: SystemMonitor,
    ):
        """Takes ownership of `cores`, which must share one dict of near-time callbacks.

        Takes ownership of `system_monitor`, the monitor that `cores` share.
        """
        if not cores:
            raise ValueError("An ExperimentDispatcher needs at least one core.")
        if len(cores) > 1 and not all(
            core.supports_concurrent_experiments for core in cores
        ):
            raise LabOneQControllerException(
                "The instruments of this device setup run one experiment at a "
                "time. Run at most one experiment at once."
            )
        if any(
            core.neartime_callbacks is not cores[0].neartime_callbacks for core in cores
        ):
            raise ValueError("The cores must share one dict of near-time callbacks.")
        self._cores = list(cores)
        self._system_monitor = system_monitor
        self._closing = False
        # The part of `aclose` in progress, for a warning if it takes too long.
        self._shutdown_step = ""
        self._device_setup = device_setup
        self._submissions = SubmissionRegistry()
        self._queues: RoundRobinQueues[ControllerSubmission] = RoundRobinQueues(
            wait_ready=self._wait_for_callback_channel,
            is_ready=_is_callback_channel_attached,
            on_drop=self._end_dropped_experiment,
        )
        # One runner per core. They start with the first experiment, and run
        # until `aclose`.
        self._runners = [
            QueueRunner(
                self._queues,
                core.execute_submission,
                can_run=lambda core=core: core.current_not_ready_reason() is None,
                # A runner cancels this wait when it stops, which must leave the
                # submission pending.
                wait_finished=lambda submission: asyncio.shield(
                    submission.completion_future
                ),
                poll_interval_s=self._READY_POLL_INTERVAL_S,
            )
            for core in self._cores
        ]

    async def connect(
        self,
        do_emulation: bool = True,
        reset_devices: bool = False,
        disable_runtime_checks: bool = True,
        timeout_s: float | None = None,
    ):
        """Connects every core to the instruments, or to the emulator under `do_emulation`.

        Starts the shared system monitor first. Raises if it fails to start, or
        the first error if connecting any core fails. A core that failed to
        connect tries again in the background, as
        `ControllerCore.get_not_ready_reason` describes.
        """
        await self._system_monitor.connect(
            do_emulation=do_emulation, timeout_s=timeout_s
        )
        results = await asyncio.gather(
            *(
                core.connect(
                    do_emulation=do_emulation,
                    # One reset brings the instruments to a known state for every core.
                    reset_devices=reset_devices and core is self._cores[0],
                    disable_runtime_checks=disable_runtime_checks,
                    timeout_s=timeout_s,
                )
                for core in self._cores
            ),
            return_exceptions=True,
        )
        _raise_first_error(results)

    async def submit_experiment(
        self,
        scheduled_experiment: ScheduledExperiment,
        queue_id: Hashable = None,
        handle: SubmissionHandle | None = None,
        callback_channel: CallbackChannel | None = None,
        coprocessor_payload_overrides: dict[str, bytes] | None = None,
    ) -> SubmissionHandle:
        """Queues an experiment on the queue `queue_id` and returns its handle.

        Raises `HardwareNotReadyError` if no core can run experiments now, and
        `LabOneQControllerException` if `handle` is in use, if the experiment
        fails validation, or once `aclose` has started.
        """
        self._raise_if_closing()
        handle = self._submissions.ensure_unique_handle(handle)
        core = self._ready_core()
        submission = await core.prepare_submission(
            scheduled_experiment, callback_channel, coprocessor_payload_overrides
        )
        # `aclose` may have started, or a concurrent submission may have taken
        # `handle`, while the core prepared this one.
        self._raise_if_closing()
        self._submissions.ensure_unique_handle(handle)
        self._submissions.add(handle, submission)
        self._queues.submit(queue_id, submission)
        for runner in self._runners:
            runner.start()
        return handle

    @property
    def neartime_callbacks(self) -> dict[str, Callable]:
        return self._cores[0].neartime_callbacks

    async def get_not_ready_reason(self) -> str | None:
        """Returns why the dispatcher cannot run experiments now, or None if it can.

        It cannot while the instruments are not ready, or while no core can run
        experiments.
        """
        return self._current_not_ready_reason()

    async def wait_until_ready(self, timeout_s: float):
        """Returns once a core can run experiments.

        Raises `HardwareNotReadyError` after `timeout_s` seconds.
        """
        deadline = time.monotonic() + timeout_s
        while (reason := await self.get_not_ready_reason()) is not None:
            if time.monotonic() >= deadline:
                raise HardwareNotReadyError(
                    f"Not ready after {timeout_s:g} s. {reason}"
                )
            await asyncio.sleep(self._READY_POLL_INTERVAL_S)

    async def merge_setup_description(
        self, instrument_topology: InstrumentTopology
    ) -> InstrumentTopology:
        """Returns `instrument_topology` with the setup description of the instruments.

        Fetches the setup description if needed. Raises if no core can run
        experiments now.
        """
        core = self._ready_core()
        return await core.merge_setup_description(instrument_topology)

    async def disable_outputs(
        self,
        device_uids: list[str] | None = None,
        logical_signals: list[str] | None = None,
        unused_only: bool = False,
    ):
        """Disables the outputs of the given logical signals or instruments.

        Without logical signals, disables every output of the given instruments,
        or of all instruments if none are given. With `unused_only`, keeps the
        outputs that a logical signal uses.
        """
        core = self._ready_core()
        await core.disable_outputs(device_uids, logical_signals, unused_only)

    def get_callback_channel(self, handle: SubmissionHandle) -> CallbackChannel | None:
        return self._submissions.get(handle).callback_channel

    async def wait_for_experiment(self, handle: SubmissionHandle):
        await self._any_core.wait_submission(self._submissions.get(handle))

    def get_experiment_status(self, handle: SubmissionHandle) -> SubmissionStatus:
        return self._any_core.submission_status(self._submissions.get(handle))

    def get_experiment_results(self, handle: SubmissionHandle) -> Results:
        """Returns the current, possibly partial, results of the experiment."""
        return to_results(
            self._device_setup,
            self._any_core.submission_results(self._submissions.get(handle)),
        )

    async def cancel_experiment(self, handle: SubmissionHandle):
        """Ends the experiment with an execution error, and returns once it has ended.

        Drops the experiment if it has not started. Stops it if it runs, once a
        running synchronous near-time callback has returned, and keeps the
        results of the near-time steps that ran. Leaves an experiment that has
        ended as it is.
        """
        submission = self._submissions.get(handle)
        if not self._queues.discard(submission):
            run = self._cancel_run(submission)
            if run is not None:
                await asyncio.wait([run])
        await self.wait_for_experiment(handle)

    async def close_submission(self, handle: SubmissionHandle):
        """Ends the experiment like `cancel_experiment`, and releases the handle at once.

        A running experiment goes on stopping in the background, once a running
        synchronous near-time callback has returned. `aclose` waits for it.
        """
        submission = self._submissions.get(handle)
        if not self._queues.discard(submission):
            self._cancel_run(submission)
        self._submissions.remove(handle)

    async def aclose(self, timeout_s: float | None = None):
        """Stops the dispatcher and disconnects its cores.

        Refuses new experiments as soon as it is called. Drops the queued
        experiments. Waits up to `timeout_s` seconds, or without limit if None,
        for the running experiments to end. Then stops those that have not with
        an execution error, and stops reading the results of every experiment.
        Waits for each running synchronous near-time callback to return,
        regardless of `timeout_s`. Then disconnects every core and the system
        monitor, even if stopping the experiments or a disconnect fails.

        Raises the first error, from stopping the experiments if that failed,
        else from disconnecting. Logs every other error.

        If cancelled, stops the running experiments at once, waits for the
        shutdown despite further cancellations, and re-raises the cancellation.
        Waits up to `timeout_s` seconds after the first cancellation, or without
        limit if None. If the shutdown has not completed by then, logs a
        warning and leaves it running in the background, which logs its errors
        once it completes. Cancelling the background shutdown, as `asyncio.run`
        does once its coroutine has ended, can leave the instruments connected.
        """
        self._closing = True
        loop = asyncio.get_running_loop()
        errors: list[tuple[str, BaseException]] = []
        cancellation: asyncio.CancelledError | None = None
        cancelled_at = 0.0
        try:
            await self._wait_for_experiments(timeout_s)
        except asyncio.CancelledError as error:
            cancellation, cancelled_at = error, loop.time()
        except BaseException as wait_error:
            errors.append(("Waiting for the experiments failed.", wait_error))
        shutdown = asyncio.ensure_future(self._stop_and_disconnect())
        while not shutdown.done():
            wait_s = None
            if cancellation is not None and timeout_s is not None:
                wait_s = max(0.0, cancelled_at + timeout_s - loop.time())
            try:
                await asyncio.wait([shutdown], timeout=wait_s)
            except asyncio.CancelledError as error:
                # A cancelled `aclose` must not leave experiments running or
                # the instruments connected.
                if cancellation is None:
                    cancellation, cancelled_at = error, loop.time()
                continue
            if not shutdown.done():
                _logger.warning(
                    "The shutdown is still %s %g s after its cancellation, and "
                    "goes on in the background.",
                    self._shutdown_step,
                    timeout_s,
                )
                shutdown.add_done_callback(
                    lambda done: _log_errors(done.result(), first=None)
                )
                break
        if shutdown.done():
            errors.extend(shutdown.result())
        if cancellation is not None:
            _log_errors(errors, first=None)
            raise cancellation
        if errors:
            first = errors[0][1]
            _log_errors(errors, first=first)
            raise first

    async def _wait_for_experiments(self, timeout_s: float | None):
        submissions = [self._submissions.get(handle) for handle in self._submissions]
        # Dropping every queued experiment before waiting for any keeps the
        # runners from starting one once a running one ends.
        for submission in submissions:
            self._queues.discard(submission)
        futures = [submission.completion_future for submission in submissions]
        if futures:
            await asyncio.wait(futures, timeout=timeout_s)

    async def _stop_and_disconnect(self) -> list[tuple[str, BaseException]]:
        """Stops the experiments, then disconnects, and returns the errors in that order."""
        errors: list[tuple[str, BaseException]] = []
        self._shutdown_step = "stopping the experiments"
        try:
            await self._stop_experiments()
        except Exception as stop_error:
            errors.append(("Stopping the experiments failed.", stop_error))
        self._shutdown_step = "disconnecting from the instruments"
        errors.extend(
            ("Disconnecting from the instruments failed.", error)
            for error in await self._disconnect()
        )
        return errors

    async def _stop_experiments(self):
        running = [
            submission
            for submission in (
                self._submissions.get(handle) for handle in self._submissions
            )
            if not submission.completion_future.done()
        ]
        if running:
            _logger.warning("Stopping %d running experiments.", len(running))
            for submission in running:
                self._any_core.abort_submission(
                    submission, "The experiment was stopped by a shutdown."
                )
            _raise_first_error(
                await asyncio.gather(
                    *(runner.cancel() for runner in self._runners),
                    return_exceptions=True,
                )
            )
        for core in self._cores:
            await core.abort_result_reads()
        _raise_first_error(
            await asyncio.gather(
                *(runner.stop() for runner in self._runners), return_exceptions=True
            )
        )
        await self._queues.drop_queued()

    async def _disconnect(self) -> list[BaseException]:
        """Disconnects every core, then the system monitor, and returns the errors in that order."""
        results = await asyncio.gather(
            *(core.disconnect() for core in self._cores),
            return_exceptions=True,
        )
        errors = [r for r in results if isinstance(r, BaseException)]
        try:
            await self._system_monitor.disconnect()
        except Exception as error:
            errors.append(error)
        return errors

    def _cancel_run(
        self, submission: ControllerSubmission
    ) -> asyncio.Task[None] | None:
        """Cancels the run of `submission` if it is in progress, and returns the run."""
        for runner in self._runners:
            if (run := runner.cancel_run(submission)) is not None:
                return run
        return None

    @property
    def _any_core(self) -> ControllerCore:
        # The submission methods of a core use none of its state, so any core serves.
        return self._cores[0]

    def _ready_core(self) -> ControllerCore:
        """Returns a core that can run experiments now, or the first core if none can."""
        reasons = self._core_not_ready_reasons()
        return self._cores[reasons.index(None) if None in reasons else 0]

    def _raise_if_closing(self):
        if self._closing:
            raise LabOneQControllerException(
                "The controller is shutting down and accepts no experiments."
            )

    def _end_dropped_experiment(
        self, submission: ControllerSubmission, reason: DropReason
    ):
        if reason is DropReason.NOT_READY:
            channel = submission.callback_channel
            assert channel is not None
            message = (
                f"The client callback channel was not attached within "
                f"{channel.absence_timeout_s:.0f} s of the experiment becoming "
                f"ready to run."
            )
        elif reason is DropReason.DISCARDED:
            message = "The experiment was cancelled before it started."
        else:
            message = "The experiment was dropped by a shutdown before it started."
        self._any_core.abort_submission(submission, message)

    def _current_not_ready_reason(self) -> str | None:
        if (reason := self._system_monitor.not_ready_reason) is not None:
            return reason
        reasons = self._core_not_ready_reasons()
        return None if None in reasons else reasons[0]

    def _core_not_ready_reasons(self) -> list[str | None]:
        return [core.current_not_ready_reason() for core in self._cores]

    async def _wait_for_callback_channel(
        self, submission: ControllerSubmission
    ) -> bool:
        """Waits for the client callback channel of `submission`, if it has one.

        Returns False if the channel stays detached for its absence timeout.
        """
        channel = submission.callback_channel
        return channel is None or await channel.wait_attached(restart_window=True)


def _log_errors(errors: list[tuple[str, BaseException]], first: BaseException | None):
    """Logs every error with its message, except `first`."""
    for message, error in errors:
        if error is not first:
            _logger.error(message, exc_info=error)


def _raise_first_error(results: list[object]):
    for result in results:
        if isinstance(result, BaseException):
            raise result


def _is_callback_channel_attached(submission: ControllerSubmission) -> bool:
    channel = submission.callback_channel
    return channel is None or channel.is_attached
