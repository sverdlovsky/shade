from __future__ import annotations

from datetime import datetime
from typing import Any
import discord

from src.messages.records import (
    ID_RE,
    MessageRecord,
    record_from_message,
    render_record,
)
from src.shade.config import Config
from src.shade.errors import ToolError
from src.shade.time_utils import period_date
from src.storage.store import FileStore
from src.tools.context import ToolContext

HISTORY_PAGE_SIZE = 100
DEFAULT_HISTORY_LIMIT = 20


class HistoryTool:
    '''Implementation of the history tool.'''

    def __init__(self, store: FileStore, config: Config) -> None:
        self.store = store
        self.config = config

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        limit = args.get('limit', min(DEFAULT_HISTORY_LIMIT, self.config.history_max_messages))
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ToolError('Parameter "limit" must be an integer.')
        if not 1 <= limit <= self.config.history_max_messages:
            raise ToolError(
                f'Parameter "limit" must be between 1 and {self.config.history_max_messages}.'
            )

        # The first call reads history strictly older than the message that
        # started the turn: anything created at or after its time is already
        # known and must not spend the scan quota.
        before: discord.Object | datetime = ctx.history_anchor_time
        before_raw = args.get('before_message_id')
        if before_raw is not None:
            if isinstance(before_raw, bool):
                raise ToolError('"before_message_id" must be a string with a numeric ID.')
            before_text = str(before_raw).strip()
            if not ID_RE.fullmatch(before_text):
                raise ToolError('"before_message_id" must be a numeric message ID.')
            before_id = min(int(before_text), ctx.history_anchor_id)
            before = discord.Object(id=before_id)

        collected: list[MessageRecord] = []  # new messages, newest to oldest
        scanned = 0
        oldest_scanned_id: str | None = None
        exhausted = False
        stopped_for_limit = False
        scan_limit = self.config.history_scan_max

        while scanned < scan_limit:
            batch_limit = min(HISTORY_PAGE_SIZE, scan_limit - scanned)
            try:
                batch = [
                    message
                    async for message in ctx.channel.history(
                        limit=batch_limit, before=before, oldest_first=False
                    )
                ]
            except discord.HTTPException as exc:
                raise ToolError(f'Failed to read channel history: {exc}') from exc

            if not batch:
                exhausted = True
                break
            scanned += len(batch)
            oldest_scanned_id = str(batch[-1].id)

            candidates: list[MessageRecord] = []
            for message in batch:
                if message.id in ctx.pending_live_ids:
                    # The message is already waiting for its own reply; its own
                    # turn will save and process it, not a history read.
                    continue
                created_local = message.created_at.astimezone(self.config.timezone)
                if period_date(created_local, self.config.reset_hour) > ctx.day:
                    # The turn started before the day boundary, and this message
                    # was created in the new memory day. It must not be imported
                    # into the old day's file.
                    continue
                record = record_from_message(message, self.config.timezone)
                if record is not None:
                    candidates.append(record)

            if candidates:
                unseen = await self.store.filter_unseen(ctx.channel.id, ctx.day, candidates)
                collected.extend(unseen)

            if len(collected) >= limit:
                collected = collected[:limit]
                stopped_for_limit = True
                break

            if len(batch) < batch_limit:
                exhausted = True
                break
            before = discord.Object(id=batch[-1].id)

        next_cursor: str | None = None
        if stopped_for_limit:
            # Continue strictly older than the oldest returned message.
            # Unseen new messages from the same batch are not lost.
            next_cursor = collected[-1].id if collected else oldest_scanned_id
        elif not exhausted and oldest_scanned_id is not None:
            # Hit the scan limit: some history may remain.
            next_cursor = oldest_scanned_id

        accepted = await self.store.append_history(ctx.channel.id, ctx.day, list(reversed(collected)))
        day_text = ctx.day.isoformat()

        lines = [
            f'Messages scanned in history: {scanned}.',
            f'New messages: {len(accepted)}. ',
            f'They are already saved to context/{ctx.channel.id}/{day_text} and shown below once.',
        ]
        if accepted:
            lines.append('')
            lines.extend(render_record(record) for record in accepted)
        else:
            lines.append(
                'No new text messages: the scanned ones are already in the current '
                'day\'s context or contain no text.'
            )
        lines.append('')
        if next_cursor is not None:
            lines.append(
                f'To continue with older messages, call history with '
                f'before_message_id="{next_cursor}".'
            )
        else:
            lines.append('The channel history has ended.')
        return '\n'.join(lines)
