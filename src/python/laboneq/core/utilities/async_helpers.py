# Copyright 2023 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import concurrent
import concurrent.futures
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import suppress
from typing import Generic, TypeVar

T = TypeVar("T")


async def wait_for(awaitable: Awaitable[T], timeout_s: float | None) -> T:
    """Await *awaitable* for at most *timeout_s* seconds (None: no limit).

    Raises `TimeoutError` on expiry, like `asyncio.wait_for`, but
    never drops a cancellation of the caller: before Python 3.12,
    `asyncio.wait_for` returns the inner result when it completes in the same
    loop iteration as the cancellation arrives, and the caller carries on as if
    nobody had cancelled it.
    """
    inner = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({inner}, timeout=timeout_s)
    except asyncio.CancelledError:
        inner.cancel()
        with suppress(asyncio.CancelledError):
            await inner
        raise
    if not done:
        inner.cancel()
        with suppress(asyncio.CancelledError):
            await inner
        raise TimeoutError
    return inner.result()


async def wait_through_cancellation(
    task: asyncio.Future[object], on_cancel: Callable[[], object] | None = None
) -> None:
    """Waits for *task* to end, even if the caller is cancelled meanwhile.

    Does not cancel *task*. The first cancellation of the caller calls
    *on_cancel*, if given, and is re-raised once *task* has ended. Does not
    raise the exception of *task*.
    """
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError as error:
            if cancellation is None:
                cancellation = error
                if on_cancel is not None:
                    on_cancel()
    if cancellation is not None:
        raise cancellation


# Required to keep sync interface callable from Jupyter Notebooks
# See https://blog.jupyter.org/ipython-7-0-async-repl-a35ce050f7f7
class EventLoopHolder:
    """Manages a background event loop running in a daemon thread.

    This class provides a wrapper for a background event loop that operates in a
    separate daemon thread. The event loop remains active for the entire lifetime
    of the process.

    **Warning:**
    This class does not provide an automatism to terminate the event loop. It is the
    caller's responsibility to ensure that this class is instantiated only once
    per desired event loop scope, that the instance is reused as needed, or a call
    to stop() is issued.
    """

    def __init__(self):
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def run(self, func: Callable[..., Coroutine[None, None, T]], *args, **kwargs) -> T:
        """Runs `func(*args, **kwargs)` as a task on the event loop and returns its result.

        The first `KeyboardInterrupt` in the calling thread during the call
        cancels the task and waits for it to end. If the task ends with the
        cancellation, re-raises the `KeyboardInterrupt`, and otherwise returns
        its result or raises its exception. A second `KeyboardInterrupt` during
        the call raises at once, and leaves the task running on the loop.
        """
        self._ensure_event_loop()
        assert self._loop is not None
        # The future that `run_coroutine_threadsafe` returns is done once it is
        # cancelled, before the task has ended. `outcome` is set only once the
        # task has ended.
        outcome: concurrent.futures.Future[T] = concurrent.futures.Future()
        call = asyncio.run_coroutine_threadsafe(
            _settle(func(*args, **kwargs), outcome), self._loop
        )
        try:
            return self._wait_with_yielding(outcome)
        except KeyboardInterrupt as interrupt:
            call.cancel()
            try:
                return self._wait_with_yielding(outcome)
            except asyncio.CancelledError:
                raise interrupt from None

    def start(self) -> None:
        if not self._loop:
            self._loop = asyncio.new_event_loop()
        self._ensure_event_loop()

    def stop(self) -> None:
        if self._loop:
            self._loop.stop()
            while self._loop.is_running():
                self._loop.call_soon_threadsafe(lambda: None)  # wake up the loop
                time.sleep(0.01)
            self._loop.close()
        self._loop = None
        self._thread = None

    def _ensure_event_loop(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._event_loop_thread, daemon=True)
            self._thread.start()

    def _event_loop_thread(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _wait_with_yielding(self, future: concurrent.futures.Future[T]) -> T:
        while True:
            try:
                # Exit the wait every 0.1 s, so that a `KeyboardInterrupt` can
                # raise in the calling thread, balancing responsiveness and CPU
                # load.
                return future.result(timeout=0.1)  # @IgnoreException
            except concurrent.futures.TimeoutError:
                pass


async def _settle(
    coro: Coroutine[None, None, T], outcome: concurrent.futures.Future[T]
) -> None:
    """Awaits *coro*, and sets its result or exception on *outcome*.

    Sets *outcome* also if *coro* is cancelled, and raises the exception of
    *coro* again.
    """
    try:
        outcome.set_result(await coro)
    except BaseException as error:
        outcome.set_exception(error)
        raise


class AsyncWorker(Generic[T]):
    """Base class for async workers that process queued items sequentially.

    Pass the `run_one` coroutine that implements the processing logic.

    The worker stops automatically when the queue is empty for a specified number of cycles,
    and restarts processing when new items are submitted.

    Calling `stop` will block until all items in the queue are processed and the worker is stopped.

    Make sure no exceptions escape from `run_one` — they'll only be
    caught by the worker lifecycle logic as a last resort, and likely at an inappropriate point
    in execution, and also will prevent the worker from processing subsequent items.
    """

    def __init__(
        self,
        *,
        run_one: Callable[[T], Coroutine[None, None, None]],
        max_idle_cycles: int = 5,
        cycle_timeout: float = 1.0,
    ):
        self._run_one = run_one
        self._max_idle_cycles = max_idle_cycles
        self._cycle_timeout = cycle_timeout
        self._idle_cycles = 0
        self._task: asyncio.Task | None = None
        self._queue = asyncio.Queue[T]()
        self._cancelling = False
        # Whether `run_one` has an item in progress.
        self._processing = False

    async def _worker(self):
        try:
            # `run_one` may swallow the cancellation of its item, so `cancel` also
            # stops the loop between items.
            while not self._cancelling:
                try:
                    item = await wait_for(self._queue.get(), self._cycle_timeout)
                    self._idle_cycles = 0
                    self._processing = True
                    await self._run_one(item)
                    self._processing = False
                    self._queue.task_done()
                except TimeoutError:
                    self._idle_cycles += 1
                    if self._idle_cycles >= self._max_idle_cycles:
                        # Idle timeout reached. Stopping background task.
                        break
        except asyncio.CancelledError:
            pass
        finally:
            self._idle_cycles = 0

    async def _start_if_needed(self):
        if self._task is not None and self._task.done():
            # Catch any leftover uncaught exceptions from a previous run
            await self._finalize_task()
        if self._task is None:
            self._task = asyncio.create_task(self._worker())

    async def submit(self, item: T):
        await self._queue.put(item)
        await self._start_if_needed()

    async def stop(self):
        if self._task is not None:
            # Complete the queue, but avoid waiting forever if the worker
            # stops unexpectedly (e.g. due to an uncaught exception)
            join = asyncio.create_task(self._queue.join())
            try:
                await asyncio.wait(
                    [join, self._task], return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                # the queue is not joined if the worker task stopped mid-item
                join.cancel()
                # `stop` must not return with a task of its own still pending.
                await asyncio.wait([join])
            self._task.cancel()
            await self._finalize_task()

    async def cancel(self):
        """Stops the worker at once, and drops the queued items.

        The item in progress stays unfinished.
        """
        while not self._queue.empty():
            self._queue.get_nowait()
            self._queue.task_done()
        if self._task is None:
            return
        self._cancelling = True
        try:
            self._task.cancel()
            await self._finalize_task()
        finally:
            self._cancelling = False
        if self._processing:
            # Otherwise the queue counts the interrupted item as unfinished, and a
            # later `stop` waits for it.
            self._processing = False
            self._queue.task_done()

    async def _finalize_task(self):
        assert self._task is not None
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
