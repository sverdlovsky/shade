from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any


@dataclass(frozen=True)
class ToolContext:
    channel: Any
    day: date
    # Live messages of this channel that are already queued but not yet
    # processed. read_history must not steal them from their own turn.
    pending_live_ids: set[int]
    # ID of the message that started the turn. History is read only strictly
    # older than it: newer messages belong to later turns.
    history_anchor_id: int
