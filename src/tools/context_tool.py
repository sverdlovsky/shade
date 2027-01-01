from __future__ import annotations

from datetime import date
from typing import Any
import re

from src.shade.errors import ToolError
from src.storage.store import FileStore
from src.tools.context import ToolContext

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ContextTool:
    """Implementation of the context tool.

    Reads the saved context of the current channel for a given memory day.
    The channel is always taken from the incoming message, not from the model.
    """

    def __init__(self, store: FileStore) -> None:
        self.store = store

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        raw_date = args.get("date")
        if not isinstance(raw_date, str) or not DATE_RE.fullmatch(raw_date.strip()):
            raise ToolError("Parameter 'date' must be a date in YYYY-MM-DD format.")
        day_text = raw_date.strip()
        try:
            day = date.fromisoformat(day_text)
        except ValueError as exc:
            raise ToolError(
                "Parameter 'date' must be a valid date in YYYY-MM-DD format."
            ) from exc
        text = await self.store.load_context(ctx.channel.id, day)
        if not text.strip():
            return f"No context messages for the current channel on {day_text}."
        return text
