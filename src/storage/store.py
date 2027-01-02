from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from src.messages.records import MessageRecord
from src.storage.actor import DiskActor
from src.storage.context import ContextStore
from src.storage.memory import MemoryStore

MEMORY_DIR_NAME = "memory"
CONTEXT_DIR_NAME = "context"


class FileStore:
    """Facade for all local storage operations.

    All disk work runs through one DiskActor queue, one operation at a time.
    """

    def __init__(self, root: Path, max_document_chars: int) -> None:
        self.root = root
        memory_root = (root / MEMORY_DIR_NAME).resolve(strict=False)
        context_root = (root / CONTEXT_DIR_NAME).resolve(strict=False)
        self._actor = DiskActor()
        self._context = ContextStore(context_root)
        self._memory = MemoryStore(memory_root, max_document_chars)

    async def start(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._memory.root.mkdir(parents=True, exist_ok=True)
        self._context.root.mkdir(parents=True, exist_ok=True)
        await self._actor.start()

    async def stop(self) -> None:
        await self._actor.stop()

    async def load_context(self, channel_id: Any, day: date) -> str:
        return await self._actor.submit(self._context.load_context, channel_id, day)

    async def filter_unseen(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        return await self._actor.submit(
            self._context.filter_unseen, channel_id, day, candidates
        )

    async def append_messages(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        return await self._actor.submit(
            self._context.append_messages, channel_id, day, candidates
        )

    async def append_history(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        return await self._actor.submit(
            self._context.append_history, channel_id, day, candidates
        )

    async def memory_read(
        self,
        raw_path: str,
        offset: int | None = None,
        limit: int | None = None,
    ) -> str:
        return await self._actor.submit(
            self._memory.read, raw_path, offset, limit
        )

    async def memory_write(self, raw_path: str, content: str) -> tuple[str, int]:
        return await self._actor.submit(self._memory.write, raw_path, content)

    async def memory_edit(
        self, raw_path: str, old_string: str, new_string: str, replace_all: bool
    ) -> tuple[str, int]:
        return await self._actor.submit(
            self._memory.edit, raw_path, old_string, new_string, replace_all
        )

    async def memory_grep(
        self, pattern: str, raw_path: str, include: str | None
    ) -> str:
        return await self._actor.submit(
            self._memory.grep, pattern, raw_path, include
        )
