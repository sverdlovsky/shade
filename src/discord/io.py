from __future__ import annotations

from typing import Any, AsyncIterator
from contextlib import asynccontextmanager

DISCORD_SAFE_CHUNK = 1900


def split_discord_message(text: str, limit: int = DISCORD_SAFE_CHUNK) -> list[str]:
    """Split a reply into parts without losing characters: ''.join(parts) == text."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    rest = text
    while len(rest) > limit:
        window = rest[:limit]
        cut = window.rfind("\n")
        if cut < limit // 2:
            cut = window.rfind(" ")
        if cut < limit // 2:
            cut = limit
        else:
            cut += 1  # keep the separator in the current chunk
        chunk = rest[:cut]
        if not chunk.strip():
            cut = limit
            chunk = window
        parts.append(chunk)
        rest = rest[cut:]
    if rest:
        parts.append(rest)
    return parts


@asynccontextmanager
async def typing_if_possible(channel: Any) -> AsyncIterator[None]:
    """Show typing when possible; any indicator failure must not break the answer."""
    context_manager: Any = None
    entered = False
    try:
        try:
            context_manager = channel.typing()
            await context_manager.__aenter__()
            entered = True
        except Exception:  # noqa: BLE001 - the typing indicator must not break the answer
            entered = False
        yield
    finally:
        if entered and context_manager is not None:
            try:
                await context_manager.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
