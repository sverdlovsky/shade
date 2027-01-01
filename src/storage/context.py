from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any
import os

from src.messages.records import (
    ID_RE,
    MessageRecord,
    normalize_record,
    render_record,
)
from src.shade.errors import StorageError


def _id_string(value: Any, label: str = "ID") -> str:
    text = str(value).strip()
    if not ID_RE.fullmatch(text):
        raise StorageError(f"Invalid {label}: {value!r}")
    return text


class ContextStore:
    """Read and append per-channel context TSV files.

    All methods here are synchronous and are called through the shared disk
    actor. Message IDs are remembered in memory for the current day so the
    same message cannot enter the context twice.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        # (channel_id, YYYY-MM-DD) -> set of message IDs for that day
        self._seen: dict[tuple[str, str], set[str]] = {}

    def _context_paths(self, channel_id: Any, day: date) -> tuple[Path, str, str]:
        channel = _id_string(channel_id, "channel ID")
        day_text = day.isoformat()
        tsv = self.root / channel / day_text
        return tsv, channel, day_text

    def _read_context_text(self, path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            raise StorageError(f"Failed to read {path}: {exc}") from exc

    def _prune_old_days(self, channel: str, day_text: str) -> None:
        """Drop in-memory message IDs for past days of this channel."""
        stale = [key for key in self._seen if key[0] == channel and key[1] < day_text]
        for key in stale:
            self._seen.pop(key, None)

    def _ensure_day_loaded(self, channel_id: Any, day: date) -> set[str]:
        _tsv, channel, day_text = self._context_paths(channel_id, day)
        key = (channel, day_text)
        self._prune_old_days(channel, day_text)
        return self._seen.setdefault(key, set())

    def load_context(self, channel_id: Any, day: date) -> str:
        tsv, _channel, _day_text = self._context_paths(channel_id, day)
        return self._read_context_text(tsv) or ""

    def filter_unseen(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        seen = self._ensure_day_loaded(channel_id, day)
        result: list[MessageRecord] = []
        for candidate in candidates:
            record = normalize_record(candidate)
            if record.id not in seen:
                result.append(record)
        return result

    def append_messages(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        tsv, channel, day_text = self._context_paths(channel_id, day)
        key = (channel, day_text)
        base_seen = self._ensure_day_loaded(channel_id, day)
        new_seen = set(base_seen)
        accepted: list[MessageRecord] = []
        for candidate in candidates:
            record = normalize_record(candidate)
            if record.id in new_seen:
                continue
            new_seen.add(record.id)
            accepted.append(record)

        if not accepted:
            return []

        try:
            tsv.parent.mkdir(parents=True, exist_ok=True)
            with tsv.open("a", encoding="utf-8", newline="\n") as handle:
                for record in accepted:
                    handle.write(render_record(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            self._seen.pop(key, None)
            raise

        self._seen[key] = new_seen
        return accepted
