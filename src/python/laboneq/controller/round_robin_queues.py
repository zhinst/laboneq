# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Hashable

T = TypeVar("T")

_logger = logging.getLogger(__name__)


class DropReason(Enum):
    """The reason `RoundRobinQueues` dropped an item that no taker took."""

    # `wait_ready` returned False for the item.
    NOT_READY = "not_ready"
    # `discard` removed the item.
    DISCARDED = "discarded"
    # `drop_queued` found the item still queued.
    STOPPED = "stopped"


class RoundRobinQueues(Generic[T]):
    """Queues of items that takers take in turn, one queue after another.

    `take` returns the first item of the next queue in turn, so each queue
    gives out its items in submission order, and the queues take turns. A
    taker that takes an item from a queue pins the queue: until `finished` has
    been called for every item taken from it, only that taker takes from the
    queue.

    An item is taken at its turn if `is_ready` returns True for it. Otherwise
    `take` skips its queue and starts `wait_ready` for it, which signals a
    change once it returns True. If `wait_ready` returns False, the queues
    drop the item. `wait_ready` must not raise.

    Every item leaves its queue by being taken or dropped. The queues pass each
    dropped item to `on_drop` once, with its `DropReason`. If `on_drop` raises,
    the queues log the exception and go on.
    """

    def __init__(
        self,
        *,
        wait_ready: Callable[[T], Awaitable[bool]],
        is_ready: Callable[[T], bool],
        on_drop: Callable[[T, DropReason], None] = lambda item, reason: None,
    ):
        self._wait_ready = wait_ready
        self._is_ready = is_ready
        self._on_drop = on_drop
        # Dict order is the order in which the queues take their turns.
        self._queues: dict[Hashable, deque[_Entry[T]]] = {}
        # The taker of each queue with an unfinished item. Only that taker
        # takes items from the queue.
        self._pins: dict[Hashable, _Pin] = {}
        self._changed = asyncio.Event()

    def submit(self, queue_id: Hashable, item: T):
        """Appends `item` to the queue `queue_id`, creating the queue if needed."""
        self._queues.setdefault(queue_id, deque()).append(_Entry(item))
        self._changed.set()

    def take(self, taker: Hashable) -> tuple[Hashable, T] | None:
        """Takes the next ready item in turn for `taker`, with its queue id.

        Returns None if no queue has an item for `taker` now.
        """
        for queue_id, queue in list(self._queues.items()):
            pin = self._pins.get(queue_id)
            if pin is not None and pin.taker is not taker:
                continue
            entry = queue[0]
            if not self._is_ready(entry.item):
                if entry.gate is None:
                    entry.gate = asyncio.create_task(self._gate(entry))
                continue
            queue.popleft()
            if entry.gate is not None:
                entry.gate.cancel()
            # The served queue takes its next turn after every other queue.
            del self._queues[queue_id]
            if queue:
                self._queues[queue_id] = queue
            self._pins.setdefault(queue_id, _Pin(taker)).unfinished += 1
            return queue_id, entry.item
        return None

    def finished(self, queue_id: Hashable):
        """Records that an item taken from the queue `queue_id` has finished."""
        pin = self._pins[queue_id]
        pin.unfinished -= 1
        if pin.unfinished == 0:
            del self._pins[queue_id]
        self._changed.set()

    def discard(self, item: T) -> bool:
        """Drops `item` if it is still queued.

        Returns whether it was dropped.
        """
        for queue_id, queue in self._queues.items():
            for entry in queue:
                if entry.item is item:
                    self._remove(queue_id, entry)
                    self._drop([entry], DropReason.DISCARDED)
                    return True
        return False

    async def drop_queued(self):
        """Drops every queued item, once its `wait_ready` call has ended."""
        entries = [entry for queue in self._queues.values() for entry in queue]
        self._queues.clear()
        self._changed.set()
        gates = [entry.gate for entry in entries if entry.gate is not None]
        for gate in gates:
            gate.cancel()
        if gates:
            await asyncio.wait(gates)
        self._drop(entries, DropReason.STOPPED)

    async def wait_for_change(self, poll_interval_s: float):
        """Returns once the queues change, or after `poll_interval_s` while items are queued.

        A taker that cannot take now polls, since a change outside the queues,
        such as the taker becoming able to run, signals nothing.
        """
        self._changed.clear()
        timeout_s = poll_interval_s if self._queues else None
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._changed.wait(), timeout_s)

    async def _gate(self, entry: _Entry[T]):
        ready = await self._wait_ready(entry.item)
        # The gate must not cancel itself.
        entry.gate = None
        if ready:
            self._changed.set()
            return
        for queue_id, queue in self._queues.items():
            if queue and queue[0] is entry:
                self._remove(queue_id, entry)
                self._drop([entry], DropReason.NOT_READY)
                return

    def _remove(self, queue_id: Hashable, entry: _Entry[T]):
        queue = self._queues[queue_id]
        queue.remove(entry)
        if entry.gate is not None:
            entry.gate.cancel()
        if not queue:
            del self._queues[queue_id]
        self._changed.set()

    def _drop(self, entries: list[_Entry[T]], reason: DropReason):
        # One item whose hook raises must not keep the others from being dropped.
        for entry in entries:
            try:
                self._on_drop(entry.item, reason)
            except Exception:
                _logger.exception("Dropping a queued item failed")


@dataclass(eq=False)
class _Entry(Generic[T]):
    item: T
    gate: asyncio.Task[None] | None = None


@dataclass(eq=False)
class _Pin:
    taker: Hashable
    unfinished: int = 0
