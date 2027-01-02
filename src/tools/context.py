from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any


@dataclass(frozen=True)
class ToolContext:
    channel: Any
    day: date
    # Live messages of this channel that are already queued but not yet
    # processed. history must not steal them from their own turn.
    pending_live_ids: set[int]
    # ID and creation time of the message that started the turn. History is
    # read only strictly older than it: newer messages belong to later turns.
    history_anchor_id: int
    history_anchor_time: datetime
