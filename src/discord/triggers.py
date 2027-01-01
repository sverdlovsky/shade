from __future__ import annotations

import re

# "shade" or the Russian spelling, followed by a non-word character or the end.
TRIGGER_NAME_RE = re.compile(
    "^(?:shade|\u0448\u0435\u0439\u0434)(?!\\w)",
    re.IGNORECASE,
)


def is_addressed_to_bot(content: str, bot_user_id: int | None) -> bool:
    """Accept only messages that start with the bot name or a bot mention."""
    if TRIGGER_NAME_RE.match(content):
        return True
    if bot_user_id is None:
        return False
    return content.startswith(f"<@{bot_user_id}>") or content.startswith(f"<@!{bot_user_id}>")
