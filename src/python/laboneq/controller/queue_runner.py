# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import TYPE_CHECKING, Generic, TypeVar

from laboneq.core.utilities.async_helpers import wait_through_cancellation

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Hashable

    from laboneq.controller.round_robin_queues import RoundRobinQueues

T = TypeVar("T")

_logger = logging.getLogger(__name__)


class QueueRunner(Generic[T]):
    """Takes items from `RoundRobinQueues` in turn and runs them one at a time.

    Takes items from `start` until `stop` or `cancel`, and none while `can_run`
    returns False. While it cannot take an item, it waits for the queues to
    change, and while items are queued it checks again every
    `poll_interval_s` seconds.

    An item stays unfinished after its run returns, until `wait_finished`
    returns for it. Without `wait_finished`, an item finishes when its run
    returns. `wait_finished` must not raise.

    `run` records the errors of its item. If it raises an `Exception`, the
    runner logs it and goes on with the next item. If `can_run`, or the
    `is_ready` of the queues, raises an `Exception`, the runner logs the first
    of consecutive failures, and tries again as if it could not take an item.
    Any other exception ends the runner, which then takes no more items.
    """

    def __init__(
        self,
        queues: RoundRobinQueues[T],
        run: Callable[[T], Coroutine[None, None, None]],
        *,
        can_run: Callable[[], bool] = lambda: True,
        wait_finished: Callable[[T], Awaitable[object]] | None = None,
        poll_interval_s: float = 0.1,
    ):
        self._queues = queues
        self._run = run
        self._can_run = can_run
        self._wait_finished = wait_finished
        self._poll_interval_s = poll_interval_s
        self._task: asyncio.Task[None] | None = None
        # The item in progress, with the task that runs it.
        self._running: tuple[T, asyncio.Task[None]] | None = None
        self._run_started = False
        self._cancel_on_start = False
        self._finish_waits: set[asyncio.Task[None]] = set()
        # Whether the last attempt to take an item raised.
        self._take_failed = False

    def start(self):
        """Starts taking items, unless the runner has started already."""
        if self._task is None:
            self._task = asyncio.create_task(self._work())

    def cancel_run(self, item: T) -> asyncio.Task[None] | None:
        """Cancels the run of `item` if it is in progress, and returns the run.

        Returns None if `item` is not in progress. The runner goes on with the
        next item once the run has ended, and `item` then waits for
        `wait_finished`, as after a run that returned.
        """
        if self._running is None or self._running[0] is not item:
            return None
        run = self._running[1]
        if self._run_started:
            run.cancel()
        else:
            self._cancel_on_start = True
        return run

    async def stop(self):
        """Waits for the run in progress to end, then stops taking items.

        The items waiting for `wait_finished` stay unfinished.
        """
        if self._running is not None:
            await asyncio.wait([self._running[1]])
        await self._end()

    async def cancel(self):
        """Cancels the run in progress, and stops once that run has ended.

        The cancelled item and the items waiting for `wait_finished` stay
        unfinished.
        """
        await self._end()

    async def _end(self):
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        waits = list(self._finish_waits)
        for wait in waits:
            wait.cancel()
        if waits:
            await asyncio.wait(waits)

    async def _work(self):
        while True:
            taken = self._take()
            if taken is None:
                await self._queues.wait_for_change(self._poll_interval_s)
                continue
            queue_id, item = taken
            # The run is a task of its own, so that `cancel_run` can cancel it
            # alone and the runner goes on. Cancelling the runner cancels the
            # run, and the runner ends once the run has.
            self._run_started = False
            self._cancel_on_start = False
            run = asyncio.ensure_future(self._run_logging_errors(item))
            self._running = (item, run)
            try:
                await wait_through_cancellation(run, on_cancel=run.cancel)
                if not run.cancelled():
                    run.result()
            except BaseException:
                # The runner stops, so its queue does not wait for the item
                # to finish.
                self._queues.finished(queue_id)
                raise
            finally:
                self._running = None
            if self._wait_finished is None:
                self._queues.finished(queue_id)
            else:
                wait = asyncio.create_task(self._finish(queue_id, item))
                self._finish_waits.add(wait)
                wait.add_done_callback(self._finish_waits.discard)

    def _take(self) -> tuple[Hashable, T] | None:
        try:
            taken = self._queues.take(self) if self._can_run() else None
        except Exception:
            if not self._take_failed:
                _logger.exception("Taking a queued item failed")
            self._take_failed = True
            return None
        self._take_failed = False
        return taken

    async def _finish(self, queue_id: Hashable, item: T):
        assert self._wait_finished is not None
        try:
            await self._wait_finished(item)
        finally:
            # A runner that stops waiting releases the queue, so that other
            # runners can take its next items.
            self._queues.finished(queue_id)

    async def _run_logging_errors(self, item: T):
        self._run_started = True
        if self._cancel_on_start:
            # `cancel_run` defers the cancellation to here, so that `_run`
            # starts and handles it.
            asyncio.current_task().cancel()
        try:
            await self._run(item)
        except Exception:
            _logger.exception("Running a queued item failed")
