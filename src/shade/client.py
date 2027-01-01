from __future__ import annotations

from collections import deque
from datetime import date, datetime
import asyncio
import json
import logging
import time

import discord

from src.discord.notices import send_tool_notice
from src.discord.triggers import is_addressed_to_bot
from src.llm.client import LLMClient
from src.shade.config import Config
from src.shade.errors import ToolError
from src.shade.prompts import load_system_prompt
from src.shade.runner import ChannelRunner
from src.shade.time_utils import next_reset_at, period_date
from src.storage.store import FileStore
from src.tools.context import ToolContext
from src.tools.schemas import build_tool_schemas
from src.tools.toolbox import Toolbox

LOG = logging.getLogger("shade")


class ShadeBot(discord.Client):
    def __init__(self, config: Config) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(intents=intents)
        self.config = config
        self.store = FileStore(config.data_dir, config.max_document_chars)
        self.llm = LLMClient(config)
        self.toolbox = Toolbox(self.store, config)
        self.tools = build_tool_schemas(config)
        self.system_prompt = load_system_prompt(config.data_dir, config.reset_hour)
        self.runners: dict[int, ChannelRunner] = {}
        self._reset_task: asyncio.Task[None] | None = None
        self._closed = False
        # Software flood protection: message times per user.
        self._user_message_times: dict[int, deque[float]] = {}

    def _allow_user_message(self, user_id: int) -> bool:
        now = time.monotonic()
        hits = self._user_message_times.get(user_id)
        if hits is None:
            hits = deque()
            self._user_message_times[user_id] = hits
        cutoff = now - self.config.user_rate_limit_window
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= self.config.user_rate_limit_messages:
            return False
        hits.append(now)
        return True

    def now(self) -> datetime:
        return datetime.now(self.config.timezone)

    def current_day(self) -> date:
        return period_date(self.now(), self.config.reset_hour)

    async def setup_hook(self) -> None:
        await self.store.start()
        self._reset_task = asyncio.create_task(self._reset_loop(), name="shade-day-reset")
        LOG.info(
            "Shade started: data=%s, timezone=%s, reset=%02d:00, model=%s",
            self.config.data_dir,
            self.config.timezone_name,
            self.config.reset_hour,
            self.config.deepseek_model,
        )

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        if not isinstance(message.content, str) or not message.content.strip():
            return
        if message.guild is not None:
            bot_user_id = self.user.id if self.user is not None else None
            if not is_addressed_to_bot(message.content, bot_user_id):
                return
        if not self._allow_user_message(message.author.id):
            LOG.warning(
                "User %s exceeded the message limit; message %s skipped",
                message.author.id,
                message.id,
            )
            return
        runner = self.runners.get(message.channel.id)
        if runner is None:
            runner = ChannelRunner(self, message.channel)
            self.runners[message.channel.id] = runner
        if not runner.enqueue_live(message):
            LOG.warning(
                "Channel queue %s is full; message %s skipped",
                message.channel.id,
                message.id,
            )

    async def execute_tool(
        self, name: str, raw_arguments: str, ctx: ToolContext
    ) -> str:
        try:
            args = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError:
            return "Error: tool arguments are not valid JSON."
        if not isinstance(args, dict):
            return "Error: tool arguments must be a JSON object."
        await send_tool_notice(ctx.channel, name, args)
        try:
            return await self.toolbox.execute(name, args, ctx)
        except ToolError as exc:
            return f"Error: {exc}"
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the model gets a safe error text
            LOG.exception("Internal error in tool %s", name)
            return "Error: internal tool failure."

    async def _reset_loop(self) -> None:
        try:
            while True:
                now = self.now()
                target = next_reset_at(now, self.config.reset_hour)
                delay = max(0.0, (target - now).total_seconds())
                await asyncio.sleep(delay)
                # Guard against an early timer wake-up: if the boundary has not
                # arrived yet, just keep sleeping until it does.
                if self.now() < target:
                    continue
                current_day = self.current_day()
                LOG.info("Memory day boundary reached: %s", current_day.isoformat())
                for runner in list(self.runners.values()):
                    runner.request_reset()
        except asyncio.CancelledError:
            return

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._reset_task is not None:
            self._reset_task.cancel()
            try:
                await self._reset_task
            except asyncio.CancelledError:
                pass
            self._reset_task = None

        runners = list(self.runners.values())
        self.runners.clear()
        if runners:
            await asyncio.gather(*(runner.stop() for runner in runners), return_exceptions=True)

        try:
            await self.store.stop()
        except Exception:  # noqa: BLE001
            LOG.exception("Error while stopping storage")

        try:
            await self.llm.close()
        except Exception:  # noqa: BLE001
            LOG.exception("Error while closing the LLM client")

        await super().close()
