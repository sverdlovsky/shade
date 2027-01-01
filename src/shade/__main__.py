from __future__ import annotations

import asyncio
import logging
import os
import sys

from src.shade.client import ShadeBot
from src.shade.config import Config
from src.shade.errors import ConfigError

LOG = logging.getLogger("shade")


async def run_bot(config: Config) -> None:
    bot = ShadeBot(config)
    try:
        await bot.start(config.discord_token)
    finally:
        await bot.close()


def main() -> int:
    logging.basicConfig(
        level=getattr(logging, (os.getenv("LOG_LEVEL") or "INFO").upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = Config.from_env()
    except ConfigError as exc:
        LOG.error("Configuration error: %s", exc)
        return 2
    try:
        asyncio.run(run_bot(config))
    except KeyboardInterrupt:
        return 130
    except ConfigError as exc:
        LOG.error("Configuration error: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
