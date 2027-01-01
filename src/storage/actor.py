from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, TypeVar
import asyncio

from src.shade.errors import StorageError

T = TypeVar("T")


@dataclass
class _DiskRequest:
    func: Callable[..., Any]
    args: tuple[Any, ...]
    future: asyncio.Future[Any]


class DiskActor:
    """Run every disk operation one at a time through a single queue.

    There are no file locks: storage requests are queued and processed
    strictly in order. This protects against races and concurrent reads and
    writes of files.
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[_DiskRequest | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._worker is not None:
            return
        self._worker = asyncio.create_task(self._run(), name="shade-storage")

    async def stop(self) -> None:
        if self._worker is None:
            return
        await self._queue.put(None)
        try:
            await self._worker
        finally:
            self._worker = None

    async def _run(self) -> None:
        while True:
            request = await self._queue.get()
            if request is None:
                self._queue.task_done()
                return
            try:
                if request.future.cancelled():
                    continue
                try:
                    result = request.func(*request.args)
                except Exception as exc:  # noqa: BLE001 - the error is passed to the caller
                    if not request.future.done():
                        request.future.set_exception(exc)
                else:
                    if not request.future.done():
                        request.future.set_result(result)
            finally:
                self._queue.task_done()

    async def submit(self, func: Callable[..., T], *args: Any) -> T:
        if self._worker is None:
            raise StorageError("Storage has not been started yet")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[T] = loop.create_future()
        await self._queue.put(_DiskRequest(func, args, future))
        return await future
