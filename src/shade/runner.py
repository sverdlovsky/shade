from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any
import asyncio
import logging

import discord

from src.discord.io import (
    DISCORD_SAFE_CHUNK,
    split_discord_message,
    typing_if_possible,
)
from src.messages.records import MessageRecord, record_from_message, render_record
from src.shade.prompts import load_system_prompt
from src.tools.context import ToolContext

if TYPE_CHECKING:
    from src.shade.client import ShadeBot

LOG = logging.getLogger("shade")

FALLBACK_ANSWER = (
    "Could not finish the answer: the tool call limit was reached "
    "or the model returned empty text."
)


@dataclass(frozen=True)
class NewMessageJob:
    message: discord.Message


@dataclass(frozen=True)
class ResetJob:
    pass


Job = NewMessageJob | ResetJob


@dataclass
class Session:
    day: date
    messages: list[dict[str, Any]]


class ChannelRunner:
    """Sequential queue for a single channel.

    Messages and resets in one channel are processed one at a time, so
    history and regular messages cannot append to the same file at once.
    """

    def __init__(self, bot: "ShadeBot", channel: Any) -> None:
        self.bot = bot
        self.channel = channel
        self.session: Session | None = None
        self._queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=bot.config.channel_queue_max)
        self._pending_live_ids: set[int] = set()
        self._task = asyncio.create_task(
            self._run(), name=f"shade-channel-{getattr(channel, 'id', 'unknown')}"
        )

    def enqueue(self, job: Job) -> bool:
        """Put a job into the channel queue. Returns False if the queue is full."""
        try:
            self._queue.put_nowait(job)
            return True
        except asyncio.QueueFull:
            return False

    def enqueue_live(self, message: discord.Message) -> bool:
        """Put a live message into the queue, marking it as awaiting a reply."""
        message_id = int(message.id)
        self._pending_live_ids.add(message_id)
        if self.enqueue(NewMessageJob(message)):
            return True
        self._pending_live_ids.discard(message_id)
        return False

    def request_reset(self) -> None:
        """Ask the runner to drop the current session at the day boundary.

        If the queue is full, the reset job is skipped; the day check in
        _ensure_session still recreates the session before the next message.
        """
        self.enqueue(ResetJob())

    async def stop(self) -> None:
        if self._task.done():
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass

    async def _run(self) -> None:
        while True:
            job = await self._queue.get()
            try:
                if isinstance(job, ResetJob):
                    self._handle_reset()
                else:
                    # The message has started processing: its fate is now owned
                    # by this turn, not by history.
                    self._pending_live_ids.discard(int(job.message.id))
                    await self._handle_message(job.message)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - one failure must not kill the channel queue
                LOG.exception(
                    "Error processing the queue of channel %s",
                    getattr(self.channel, "id", "?"),
                )
            finally:
                self._queue.task_done()

    def _handle_reset(self) -> None:
        current_day = self.bot.current_day()
        if self.session is not None and self.session.day != current_day:
            old_day = self.session.day
            self.session = None
            LOG.info(
                'Channel %s: context for %s cleared, next file is %s',
                getattr(self.channel, 'id', '?'),
                old_day.isoformat(),
                current_day.isoformat(),
            )

    async def _ensure_session(self, day: date) -> Session:
        if self.session is not None and self.session.day == day:
            return self.session
        if self.session is not None:
            self._handle_reset()
        context_text = await self.bot.store.load_context(self.channel.id, day)
        system_prompt = load_system_prompt(
            self.bot.config.data_dir,
            self.bot.config.reset_hour,
            day,
        )
        messages: list[dict[str, Any]] = [
            {'role': 'system', 'content': system_prompt}
        ]
        if context_text.strip():
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[Context of the current day from file context/{self.channel.id}/{day.isoformat()}]\n"
                        + context_text
                    ),
                }
            )
        self.session = Session(day=day, messages=messages)
        return self.session

    async def _handle_message(self, message: discord.Message) -> None:
        day = self.bot.current_day()
        record = record_from_message(message, self.bot.config.timezone)
        if record is None:
            return
        session = await self._ensure_session(day)

        accepted = await self.bot.store.append_messages(self.channel.id, day, [record])
        if not accepted:
            # The message was already read through history and is already
            # in the context. It must not be added to the API context again.
            LOG.debug(
                "Channel %s: message %s is already in the day's context, skipping",
                self.channel.id,
                message.id,
            )
            return

        session.messages.append({"role": "user", "content": render_record(accepted[0])})
        async with typing_if_possible(self.channel):
            answer = await self._generate_answer(session, message)
            await self._deliver_answer(session, answer)

    async def _generate_answer(self, session: Session, source_message: discord.Message) -> str:
        ctx = ToolContext(
            channel=self.channel,
            day=session.day,
            pending_live_ids=self._pending_live_ids,
            history_anchor_id=int(source_message.id),
            history_anchor_time=source_message.created_at,
        )
        max_rounds = self.bot.config.max_tool_rounds

        for _round in range(max_rounds):
            assistant = await self.bot.llm.complete(session.messages, self.bot.tools)
            calls = assistant.get("tool_calls") or []
            if not calls:
                content = (assistant.get("content") or "").strip()
                return content or FALLBACK_ANSWER

            # Store exactly the fields returned by the API in the working context;
            # this block never enters the context file.
            session.messages.append(
                {
                    "role": "assistant",
                    "content": assistant.get("content") or "",
                    "tool_calls": calls,
                }
            )
            for call in calls:
                function = call["function"]
                result_text = await self.bot.execute_tool(
                    function["name"], function["arguments"], ctx
                )
                session.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result_text,
                    }
                )

        # Tool round limit reached: ask for a final text without tool calls.
        assistant = await self.bot.llm.complete(
            session.messages, self.bot.tools, tool_choice="none"
        )
        if assistant.get("tool_calls"):
            return FALLBACK_ANSWER
        content = (assistant.get("content") or "").strip()
        return content or FALLBACK_ANSWER

    async def _deliver_answer(self, session: Session, answer: str) -> None:
        chunks = split_discord_message(answer, DISCORD_SAFE_CHUNK)
        sent_messages: list[Any] = []
        sent_parts: list[str] = []
        send_error: Exception | None = None

        for chunk in chunks:
            try:
                sent = await self.channel.send(
                    chunk, allowed_mentions=discord.AllowedMentions.none()
                )
            except Exception as exc:  # noqa: BLE001 - keep the parts that were already sent
                send_error = exc
                break
            sent_messages.append(sent)
            sent_parts.append(chunk)

        persist_error: Exception | None = None
        if sent_messages:
            try:
                records: list[MessageRecord] = []
                for sent in sent_messages:
                    record = record_from_message(sent, self.bot.config.timezone)
                    if record is not None:
                        records.append(record)
                if records:
                    await self.bot.store.append_messages(self.channel.id, session.day, records)
            except Exception as exc:  # noqa: BLE001 - keep both errors for logging
                persist_error = exc
            else:
                # The working API context learns about the reply only after it
                # is actually saved. Otherwise memory and file would diverge.
                session.messages.append({"role": "assistant", "content": "".join(sent_parts)})

        if send_error is not None:
            if persist_error is not None:
                LOG.error(
                    "Channel %s: reply was sent partially, and saving it failed too",
                    getattr(self.channel, "id", "?"),
                    exc_info=persist_error,
                )
            raise send_error
        if persist_error is not None:
            raise persist_error
