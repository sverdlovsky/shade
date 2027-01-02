from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo
import re

from src.shade.errors import StorageError

ID_RE = re.compile(r"^\d{1,25}$")
TIME_RE = re.compile(r'^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{5}$')


def escape_tsv(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


@dataclass(frozen=True)
class MessageRecord:
    id: str
    time: str
    user: str
    text: str


def normalize_record(record: MessageRecord) -> MessageRecord:
    record_id = str(record.id).strip()
    if not ID_RE.fullmatch(record_id):
        raise StorageError(f"Invalid message ID: {record.id!r}")
    time_value = str(record.time).strip()
    if not TIME_RE.fullmatch(time_value):
        raise StorageError(f"Invalid message time: {record.time!r}")
    user = str(record.user).strip()
    if not user:
        user = "unknown"
    text = str(record.text).replace("\x00", "")
    if not text.strip():
        raise StorageError("Empty message text cannot enter the context")
    return MessageRecord(id=record_id, time=time_value, user=user, text=text)


def render_record(record: MessageRecord) -> str:
    return f"{record.time}\t{escape_tsv(record.user)}\t{escape_tsv(record.text)}"


def record_from_message(message: Any, timezone: ZoneInfo) -> MessageRecord | None:
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        return None
    author = message.author
    username = getattr(author, "name", None) or str(getattr(author, "id", "unknown"))
    created_local = message.created_at.astimezone(timezone)
    # Hundredths of a millisecond give enough resolution to sort lines
    # lexicographically by their leading timestamp.
    time_value = f'{created_local:%H:%M:%S}.{created_local.microsecond // 10:05d}'
    return normalize_record(
        MessageRecord(
            id=str(message.id),
            time=time_value,
            user=str(username),
            text=content,
        )
    )
