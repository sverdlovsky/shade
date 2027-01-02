from __future__ import annotations

from typing import Any, Awaitable, Callable

from src.shade.config import Config
from src.shade.errors import StorageError, ToolError
from src.storage.store import FileStore
from src.tools.context import ToolContext
from src.tools.context_tool import ContextTool
from src.tools.create_title import CreateTitleTool
from src.tools.history import HistoryTool


class Toolbox:
    def __init__(self, store: FileStore, config: Config) -> None:
        self.store = store
        self.config = config
        self._history = HistoryTool(store, config)
        self._context = ContextTool(store)
        self._create_title = CreateTitleTool()
        self._handlers: dict[str, Callable[[dict[str, Any], ToolContext], Awaitable[str]]] = {
            'history': self._history.execute,
            'context': self._context.execute,
            'create_title': self._create_title.execute,
            'read': self._read,
            'write': self._write,
            'edit': self._edit,
            'grep': self._grep,
        }

    async def execute(self, name: str, args: dict[str, Any], ctx: ToolContext) -> str:
        handler = self._handlers.get(name)
        if handler is None:
            raise ToolError(f"Unknown tool: {name}")
        try:
            return await handler(args, ctx)
        except StorageError as exc:
            raise ToolError(f"Storage error: {exc}") from exc

    # ----- memory tool arguments -------------------------------------------

    @staticmethod
    def _required_path(args: dict[str, Any], primary: str = "filePath") -> str:
        value = args.get(primary)
        if value is None and primary == "filePath":
            value = args.get("path")
        if not isinstance(value, str) or not value.strip():
            raise ToolError(f"Parameter {primary!r} must be a non-empty string.")
        return value.strip()

    @staticmethod
    def _optional_positive_int(args: dict[str, Any], name: str) -> int | None:
        value = args.get(name)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ToolError(f"Parameter {name!r} must be a positive integer.")
        return value

    def _required_content(self, args: dict[str, Any]) -> str:
        value = args.get("content")
        if not isinstance(value, str):
            raise ToolError("Parameter 'content' must be a string.")
        if len(value) > self.config.max_document_chars:
            raise ToolError(
                f"File is too large: {len(value)} characters with a limit "
                f"of {self.config.max_document_chars}. Shorten the text."
            )
        return value

    # ----- memory tools -----------------------------------------------------

    async def _read(self, args: dict[str, Any], _ctx: ToolContext) -> str:
        raw_path = self._required_path(args)
        offset = self._optional_positive_int(args, "offset")
        limit = self._optional_positive_int(args, "limit")
        return await self.store.memory_read(raw_path, offset, limit)

    async def _write(self, args: dict[str, Any], _ctx: ToolContext) -> str:
        raw_path = self._required_path(args)
        content = self._required_content(args)
        relative, size = await self.store.memory_write(raw_path, content)
        return f"Wrote {size} characters to {relative}."

    async def _edit(self, args: dict[str, Any], _ctx: ToolContext) -> str:
        raw_path = self._required_path(args)
        old_string = args.get("oldString")
        new_string = args.get("newString")
        if not isinstance(old_string, str) or old_string == "":
            raise ToolError("Parameter 'oldString' must be a non-empty string.")
        if not isinstance(new_string, str):
            raise ToolError("Parameter 'newString' must be a string.")
        replace_all = args.get("replaceAll", False)
        if not isinstance(replace_all, bool):
            raise ToolError("Parameter 'replaceAll' must be a boolean.")
        relative, replacements = await self.store.memory_edit(
            raw_path, old_string, new_string, replace_all
        )
        return f"Edited {relative} ({replacements} replacement(s))."

    async def _grep(self, args: dict[str, Any], _ctx: ToolContext) -> str:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or pattern == "":
            raise ToolError("Parameter 'pattern' must be a non-empty string.")
        raw_path = args.get("path")
        if raw_path is None:
            raw_path = "."
        elif not isinstance(raw_path, str) or not raw_path.strip():
            raise ToolError("Parameter 'path' must be a non-empty string.")
        include = args.get("include")
        if include is not None and not isinstance(include, str):
            raise ToolError("Parameter 'include' must be a string.")
        if isinstance(include, str) and not include.strip():
            include = None
        return await self.store.memory_grep(pattern, raw_path, include)
