#!/usr/bin/env python3
"""Shade - a Discord bot with text memory on top of the DeepSeek API.

The entire implementation intentionally lives in a single file. Architecture
decisions are described in docs/architecture.md.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Awaitable, Callable, TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from datetime import date, datetime, timedelta
from contextlib import asynccontextmanager
from dataclasses import dataclass
from collections import deque
from pathlib import Path
import tempfile
import asyncio
import fnmatch
import logging
import json
import time
import sys
import os
import re

import discord
from openai import AsyncOpenAI

LOG = logging.getLogger("shade")

T = TypeVar("T")

ID_RE = re.compile(r"^\d{1,25}$")
TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
# "shade" or the Russian spelling of the name, followed by a non-word character or the end.
TRIGGER_NAME_RE = re.compile(
    "^(?:shade|\u0448\u0435\u0439\u0434)(?!\\w)",
    re.IGNORECASE,
)

DISCORD_SAFE_CHUNK = 1900
HISTORY_PAGE_SIZE = 100
DEFAULT_HISTORY_LIMIT = 20
GREP_MAX_MATCHES = 200
MEMORY_DIR_NAME = "memory"
SYSTEM_PROMPT_RELATIVE_PATH = Path("prompts") / "default.md"
DEFAULT_SYSTEM_PROMPT = (
    "You are Shade, a text-only participant in a Discord server. "
    "Use the read, write, edit, and grep tools only for files inside your memory "
    "directory, with paths relative to it."
)


def load_system_prompt(data_dir: Path, reset_hour: int) -> str:
    """Load the system prompt from DATA_DIR/prompts/default.md.

    The prompt is read on every call so character switching can simply change
    the file and reload the prompt. The only supported placeholder is {hour}.
    """
    path = data_dir / SYSTEM_PROMPT_RELATIVE_PATH
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        LOG.warning("System prompt file not found: %s; using the fallback prompt", path)
        return DEFAULT_SYSTEM_PROMPT
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Failed to read system prompt {path}: {exc}") from exc
    if not text.strip():
        LOG.warning("System prompt file is empty: %s; using the fallback prompt", path)
        return DEFAULT_SYSTEM_PROMPT
    return text.replace("{hour}", f"{reset_hour:02d}")


def build_system_prompt(reset_hour: int, data_dir: Path | None = None) -> str:
    """Build the static prompt for the configured day boundary.

    Kept as a thin wrapper for callers of the previous API: if data_dir is
    omitted, DATA_DIR is read from the environment.
    """
    if data_dir is None:
        data_dir = Path((os.getenv("DATA_DIR") or "data").strip()).expanduser()
    return load_system_prompt(data_dir, reset_hour)


FALLBACK_ANSWER = (
    "Could not finish the answer: the tool call limit was reached "
    "or the model returned empty text."
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class ShadeError(Exception):
    """Base application error."""


class ConfigError(ShadeError):
    pass


class StorageError(ShadeError):
    pass


class ToolError(ShadeError):
    """An error that is safe to show to the model as a tool result."""


class LLMError(ShadeError):
    pass


def _env_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise ConfigError(f"{name} must be an integer, got: {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be at most {maximum}")
    return value


def _env_optional_int(name: str, *, minimum: int | None = None) -> int | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got: {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}")
    return value


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got: {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class Config:
    discord_token: str
    deepseek_api_key: str
    deepseek_model: str
    deepseek_base_url: str
    data_dir: Path
    timezone: ZoneInfo
    timezone_name: str
    reset_hour: int
    history_max_messages: int
    history_scan_max: int
    max_document_chars: int
    max_tool_rounds: int
    llm_timeout: float
    llm_max_retries: int
    llm_max_tokens: int | None
    user_rate_limit_messages: int
    user_rate_limit_window: float
    channel_queue_max: int

    @classmethod
    def from_env(cls) -> "Config":
        missing = [
            name
            for name in ("DISCORD_TOKEN", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL")
            if not (os.getenv(name) or "").strip()
        ]
        if missing:
            raise ConfigError("Required environment variables are not set: " + ", ".join(missing))

        timezone_name = (os.getenv("TIMEZONE") or "UTC").strip()
        try:
            timezone = ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ConfigError(f"Unknown timezone TIMEZONE={timezone_name!r}") from exc

        history_max = _env_int("HISTORY_MAX_MESSAGES", 50, minimum=1, maximum=500)
        history_scan = _env_int("HISTORY_SCAN_MAX", 500, minimum=1, maximum=5000)

        return cls(
            discord_token=(os.getenv("DISCORD_TOKEN") or "").strip(),
            deepseek_api_key=(os.getenv("DEEPSEEK_API_KEY") or "").strip(),
            deepseek_model=(os.getenv("DEEPSEEK_MODEL") or "").strip(),
            deepseek_base_url=(os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip(),
            data_dir=Path((os.getenv("DATA_DIR") or "data").strip()).expanduser(),
            timezone=timezone,
            timezone_name=timezone_name,
            reset_hour=_env_int("RESET_HOUR", 4, minimum=0, maximum=23),
            history_max_messages=history_max,
            history_scan_max=history_scan,
            max_document_chars=_env_int("MAX_DOCUMENT_CHARS", 10_000, minimum=100, maximum=100_000),
            max_tool_rounds=_env_int("MAX_TOOL_ROUNDS", 8, minimum=1, maximum=32),
            llm_timeout=_env_float("DEEPSEEK_TIMEOUT", 120.0, minimum=1.0),
            llm_max_retries=_env_int("DEEPSEEK_MAX_RETRIES", 2, minimum=0, maximum=10),
            llm_max_tokens=_env_optional_int("DEEPSEEK_MAX_TOKENS", minimum=1),
            user_rate_limit_messages=_env_int("USER_RATE_LIMIT_MESSAGES", 10, minimum=1, maximum=1000),
            user_rate_limit_window=_env_float("USER_RATE_LIMIT_WINDOW", 30.0, minimum=1.0),
            channel_queue_max=_env_int("CHANNEL_QUEUE_MAX", 20, minimum=1, maximum=1000),
        )


# ---------------------------------------------------------------------------
# Time, names, and TSV format
# ---------------------------------------------------------------------------


def period_date(now: datetime, reset_hour: int) -> date:
    """Context file date for the moment now.

    A period starts at reset_hour and carries the date of its start. For
    example, Dec 29 03:59 belongs to 2026-12-28, while Dec 29 04:00 already
    belongs to 2026-12-29.
    """
    return (now - timedelta(hours=reset_hour)).date()


def next_reset_at(now: datetime, reset_hour: int) -> datetime:
    target = now.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target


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
    created_at = message.created_at
    time_value = created_at.astimezone(timezone).strftime("%H:%M")
    return normalize_record(
        MessageRecord(
            id=str(message.id),
            time=time_value,
            user=str(username),
            text=content,
        )
    )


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


# ---------------------------------------------------------------------------
# Atomic writes and paths
# ---------------------------------------------------------------------------


def _fsync_dir(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _id_string(value: Any, label: str = "ID") -> str:
    text = str(value).strip()
    if not ID_RE.fullmatch(text):
        raise StorageError(f"Invalid {label}: {value!r}")
    return text


# ---------------------------------------------------------------------------
# File storage and the single disk actor
# ---------------------------------------------------------------------------


class FileStore:
    """All disk operations are performed by one worker through a queue.

    There are no file locks: storage requests are queued and processed
    strictly one at a time. This protects against races and against
    concurrent reads and writes of files.
    """

    def __init__(self, root: Path, max_document_chars: int) -> None:
        self.root = root
        self.max_document_chars = max_document_chars
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        # (channel_id, YYYY-MM-DD) -> set of message IDs for that day
        self._seen: dict[tuple[str, str], set[str]] = {}

    async def start(self) -> None:
        if self._worker is not None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._memory_root().mkdir(parents=True, exist_ok=True)
        self._worker = asyncio.create_task(self._actor_loop(), name="shade-storage")

    async def stop(self) -> None:
        if self._worker is None:
            return
        await self._queue.put(None)
        try:
            await self._worker
        finally:
            self._worker = None

    async def _actor_loop(self) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            func, args, future = item
            try:
                if future.cancelled():
                    continue
                try:
                    result = func(*args)
                except Exception as exc:  # noqa: BLE001 - the error is passed to the caller
                    if not future.done():
                        future.set_exception(exc)
                else:
                    if not future.done():
                        future.set_result(result)
            finally:
                self._queue.task_done()

    async def _submit(self, func: Callable[..., T], *args: Any) -> T:
        if self._worker is None:
            raise StorageError("Storage has not been started yet")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[T] = loop.create_future()
        await self._queue.put((func, args, future))
        return await future

    # ----- context ---------------------------------------------------------

    def _context_paths(self, channel_id: Any, day: date) -> tuple[Path, Path, str, str]:
        channel = _id_string(channel_id, "channel ID")
        day_text = day.isoformat()
        tsv = self.root / "context" / channel / day_text
        journal = self.root / "state" / "context" / channel / f"{day_text}.jsonl"
        return tsv, journal, channel, day_text

    @staticmethod
    def _journal_line(record: MessageRecord) -> str:
        payload = {
            "id": record.id,
            "time": record.time,
            "user": record.user,
            "text": record.text,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _journal_text(self, records: list[MessageRecord]) -> str:
        if not records:
            return ""
        return "".join(self._journal_line(record) + "\n" for record in records)

    def _tsv_text(self, records: list[MessageRecord]) -> str:
        return "".join(render_record(record) + "\n" for record in records)

    def _read_context_text(self, path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            raise StorageError(f"Failed to read {path}: {exc}") from exc

    def _materialize_tsv(self, path: Path, records: list[MessageRecord]) -> None:
        content = self._tsv_text(records)
        existing = self._read_context_text(path)
        if existing == content:
            return
        if not content and existing is None:
            return
        atomic_write_text(path, content)

    def _read_journal(self, path: Path) -> list[MessageRecord]:
        """Read the journal; a damaged tail is dropped and the journal is repaired."""
        if not path.exists():
            return []
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise StorageError(f"Failed to read journal {path}: {exc}") from exc
        records: list[MessageRecord] = []
        seen: set[str] = set()
        dirty = False
        lines = raw.splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                dirty = True
                continue
            try:
                payload = json.loads(line.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("journal line is not an object")
                record = normalize_record(
                    MessageRecord(
                        id=str(payload["id"]),
                        time=str(payload["time"]),
                        user=str(payload["user"]),
                        text=str(payload["text"]),
                    )
                )
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError, StorageError) as exc:
                # Only the journal tail can be torn (records are appended at
                # the end). If there is more data after the bad line, it cannot
                # be silently truncated: that is corruption in the middle.
                if any(later.strip() for later in lines[index + 1 :]):
                    raise StorageError(
                        f"Journal {path} is corrupted in the middle (line {index + 1}). "
                        "Data after the damaged spot was not removed; restore the journal from a backup."
                    ) from exc
                dirty = True
                break
            if record.id in seen:
                dirty = True
                continue
            records.append(record)
            seen.add(record.id)
        if dirty:
            LOG.warning("Context journal %s is damaged; only intact records were kept", path)
            atomic_write_text(path, self._journal_text(records))
        return records

    def _prune_old_days(self, channel: str, day_text: str) -> None:
        """Drop in-memory message IDs for past days of this channel."""
        stale = [key for key in self._seen if key[0] == channel and key[1] < day_text]
        for key in stale:
            self._seen.pop(key, None)

    def _ensure_day_loaded(self, channel_id: Any, day: date) -> set[str]:
        tsv, journal, channel, day_text = self._context_paths(channel_id, day)
        key = (channel, day_text)
        self._prune_old_days(channel, day_text)
        if key in self._seen:
            return self._seen[key]

        journal_exists = journal.exists()
        tsv_text = self._read_context_text(tsv)
        if not journal_exists:
            if tsv_text and tsv_text.strip():
                raise StorageError(
                    f"File {tsv} exists, but the service journal {journal} is missing. "
                    "Without the journal, duplicates cannot be reliably detected. "
                    "Restore the journal or remove the context file manually."
                )
            self._seen[key] = set()
            return self._seen[key]

        records = self._read_journal(journal)
        if not records and tsv_text and tsv_text.strip():
            raise StorageError(
                f"Service journal {journal} is empty, while {tsv} contains data. "
                "Do not edit context files by hand."
            )
        self._materialize_tsv(tsv, records)
        seen = {record.id for record in records}
        self._seen[key] = seen
        return seen

    def _load_context_sync(self, channel_id: Any, day: date) -> str:
        self._ensure_day_loaded(channel_id, day)
        tsv, _journal, _channel, _day_text = self._context_paths(channel_id, day)
        return self._read_context_text(tsv) or ""

    def _filter_unseen_sync(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        seen = self._ensure_day_loaded(channel_id, day)
        result: list[MessageRecord] = []
        for candidate in candidates:
            record = normalize_record(candidate)
            if record.id not in seen:
                result.append(record)
        return result

    def _append_messages_sync(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        tsv, journal, channel, day_text = self._context_paths(channel_id, day)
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
            # Journal first (the source of truth for IDs and recovery), then
            # the materialized TSV. If a step fails, the TSV is rebuilt from
            # the journal on the next load.
            journal.parent.mkdir(parents=True, exist_ok=True)
            with journal.open("a", encoding="utf-8", newline="\n") as handle:
                for record in accepted:
                    handle.write(self._journal_line(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

            tsv.parent.mkdir(parents=True, exist_ok=True)
            with tsv.open("a", encoding="utf-8", newline="\n") as handle:
                for record in accepted:
                    handle.write(render_record(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            # Force the next call to re-read the journal and restore the TSV.
            self._seen.pop(key, None)
            raise

        self._seen[key] = new_seen
        return accepted

    async def load_context(self, channel_id: Any, day: date) -> str:
        return await self._submit(self._load_context_sync, channel_id, day)

    async def filter_unseen(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        return await self._submit(self._filter_unseen_sync, channel_id, day, candidates)

    async def append_messages(
        self, channel_id: Any, day: date, candidates: list[MessageRecord]
    ) -> list[MessageRecord]:
        return await self._submit(self._append_messages_sync, channel_id, day, candidates)

    # ----- memory files: read / write / edit / grep -------------------------

    def _memory_root(self) -> Path:
        return (self.root / MEMORY_DIR_NAME).resolve(strict=False)

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        return path == root or path.is_relative_to(root)

    def _resolve_memory_path(self, raw_path: Any) -> tuple[Path, str]:
        if not isinstance(raw_path, str):
            raise ToolError("Path must be a string.")
        text = raw_path.strip()
        if not text:
            raise ToolError("Path must not be empty.")
        if "\x00" in text:
            raise ToolError("Path must not contain NUL bytes.")
        normalized = text.replace("\\", "/")
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
            raise ToolError(
                "Absolute paths are not allowed. Use a path relative to the memory directory."
            )
        root = self._memory_root()
        candidate = (root / normalized).resolve(strict=False)
        if not self._is_within(candidate, root):
            raise ToolError("Path escapes the memory directory.")
        relative = "." if candidate == root else candidate.relative_to(root).as_posix()
        return candidate, relative

    def _memory_read_sync(
        self, raw_path: str, offset: int | None, limit: int | None
    ) -> str:
        path, relative = self._resolve_memory_path(raw_path)
        if not path.exists():
            raise ToolError(f"Path not found: {relative}")
        if path.is_dir():
            root = self._memory_root()
            entries: list[str] = []
            try:
                children = sorted(path.iterdir(), key=lambda item: item.name)
            except OSError as exc:
                raise StorageError(f"Failed to list {relative}: {exc}") from exc
            for child in children:
                try:
                    resolved = child.resolve(strict=False)
                except OSError:
                    continue
                if not self._is_within(resolved, root):
                    continue
                entries.append(child.name + ("/" if child.is_dir() else ""))
            if not entries:
                return f"Directory {relative} is empty."
            return "\n".join(entries)
        if not path.is_file():
            raise ToolError(f"Not a regular file or directory: {relative}")
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"File is not valid UTF-8 text: {relative}") from exc
        except OSError as exc:
            raise StorageError(f"Failed to read {relative}: {exc}") from exc

        if content == "":
            return "(empty file)"
        lines = content.splitlines()
        total = len(lines)
        start = max(0, (offset or 1) - 1)
        if start >= total:
            return f"(No lines: offset {offset} is past the end of the file, total {total} lines.)"
        end = total if limit is None else min(total, start + limit)
        selected = lines[start:end]
        width = max(5, len(str(total)))
        rendered = "\n".join(
            f"{start + index + 1:0{width}d}| {line}"
            for index, line in enumerate(selected)
        )
        if end < total:
            rendered += (
                f"\n\n(Showing lines {start + 1}-{end} of {total}. "
                f"Use offset={end + 1} to read more.)"
            )
        return rendered

    def _memory_write_sync(self, raw_path: str, content: str) -> tuple[str, int]:
        if not isinstance(content, str):
            raise ToolError("Parameter 'content' must be a string.")
        if len(content) > self.max_document_chars:
            raise ToolError(
                f"File is too large: {len(content)} characters with a limit "
                f"of {self.max_document_chars}. Shorten the text."
            )
        path, relative = self._resolve_memory_path(raw_path)
        if path.exists() and path.is_dir():
            raise ToolError(f"Cannot write to a directory: {relative}")
        try:
            atomic_write_text(path, content)
        except OSError as exc:
            raise StorageError(f"Failed to write {relative}: {exc}") from exc
        return relative, len(content)

    def _memory_edit_sync(
        self, raw_path: str, old_string: str, new_string: str, replace_all: bool
    ) -> tuple[str, int]:
        if not isinstance(old_string, str) or old_string == "":
            raise ToolError("Parameter 'oldString' must be a non-empty string.")
        if not isinstance(new_string, str):
            raise ToolError("Parameter 'newString' must be a string.")
        if old_string == new_string:
            raise ToolError("No changes to apply: oldString and newString are identical.")
        path, relative = self._resolve_memory_path(raw_path)
        if not path.exists():
            raise ToolError(f"File not found: {relative}")
        if path.is_dir():
            raise ToolError(f"Cannot edit a directory: {relative}")
        if not path.is_file():
            raise ToolError(f"Not a regular file: {relative}")
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"File is not valid UTF-8 text: {relative}") from exc
        except OSError as exc:
            raise StorageError(f"Failed to read {relative}: {exc}") from exc

        occurrences = content.count(old_string)
        if occurrences == 0:
            raise ToolError(f"oldString was not found in {relative}.")
        if occurrences > 1 and not replace_all:
            raise ToolError(
                f"oldString appears {occurrences} times in {relative}. "
                "Provide more surrounding context or set replaceAll=true."
            )
        if replace_all:
            updated = content.replace(old_string, new_string)
            replacements = occurrences
        else:
            updated = content.replace(old_string, new_string, 1)
            replacements = 1
        if len(updated) > self.max_document_chars:
            raise ToolError(
                f"File is too large: {len(updated)} characters with a limit "
                f"of {self.max_document_chars}. Shorten the text."
            )
        try:
            atomic_write_text(path, updated)
        except OSError as exc:
            raise StorageError(f"Failed to write {relative}: {exc}") from exc
        return relative, replacements

    def _memory_grep_sync(
        self, pattern: str, raw_path: str, include: str | None
    ) -> str:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"Invalid regular expression: {exc}") from exc
        target, relative = self._resolve_memory_path(raw_path)
        if not target.exists():
            raise ToolError(f"Path not found: {relative}")
        root = self._memory_root()

        files: list[Path] = []
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
                kept_dirs: list[str] = []
                for dirname in sorted(dirnames):
                    directory = Path(dirpath) / dirname
                    try:
                        resolved_dir = directory.resolve(strict=False)
                    except OSError:
                        continue
                    if directory.is_symlink() or not self._is_within(resolved_dir, root):
                        continue
                    kept_dirs.append(dirname)
                dirnames[:] = kept_dirs
                for filename in sorted(filenames):
                    candidate = Path(dirpath) / filename
                    try:
                        resolved_file = candidate.resolve(strict=False)
                    except OSError:
                        continue
                    if not self._is_within(resolved_file, root):
                        continue
                    if not resolved_file.is_file():
                        continue
                    files.append(candidate)
        else:
            raise ToolError(f"Not a regular file or directory: {relative}")

        matches: list[str] = []
        truncated = False
        for file_path in files:
            try:
                resolved = file_path.resolve(strict=False)
                rel_file = resolved.relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            if include:
                if not (fnmatch.fnmatch(rel_file, include) or fnmatch.fnmatch(file_path.name, include)):
                    continue
            try:
                text = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for line_number, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel_file}:{line_number}: {line}")
                    if len(matches) >= GREP_MAX_MATCHES:
                        truncated = True
                        break
            if truncated:
                break

        if not matches:
            return "No matches found."
        output = "\n".join(matches)
        if truncated:
            output += f"\n\n(Showing the first {GREP_MAX_MATCHES} matches; narrow the search.)"
        return output

    async def memory_read(
        self, raw_path: str, offset: int | None = None, limit: int | None = None
    ) -> str:
        return await self._submit(self._memory_read_sync, raw_path, offset, limit)

    async def memory_write(self, raw_path: str, content: str) -> tuple[str, int]:
        return await self._submit(self._memory_write_sync, raw_path, content)

    async def memory_edit(
        self, raw_path: str, old_string: str, new_string: str, replace_all: bool
    ) -> tuple[str, int]:
        return await self._submit(
            self._memory_edit_sync, raw_path, old_string, new_string, replace_all
        )

    async def memory_grep(
        self, pattern: str, raw_path: str, include: str | None
    ) -> str:
        return await self._submit(self._memory_grep_sync, pattern, raw_path, include)


# ---------------------------------------------------------------------------
# LLM adapter: text only and allowed fields only
# ---------------------------------------------------------------------------


def _sanitize_outgoing_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pass through only text Chat Completions messages.

    This is a software safeguard: images, audio, reasoning fields, and
    arbitrary extra keys cannot reach the request.
    """
    result: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role in {"system", "user"}:
            content = message.get("content")
            if not isinstance(content, str):
                raise LLMError(f"Message with role {role} must have a string content")
            result.append({"role": role, "content": content})
        elif role == "assistant":
            content = message.get("content") or ""
            if not isinstance(content, str):
                raise LLMError("Assistant reply must be text")
            item: dict[str, Any] = {"role": "assistant", "content": content}
            tool_calls = message.get("tool_calls")
            if tool_calls:
                clean_calls: list[dict[str, Any]] = []
                for call in tool_calls:
                    if call.get("type") != "function":
                        raise LLMError("Only function tool calls are allowed")
                    function = call.get("function") or {}
                    name = function.get("name")
                    arguments = function.get("arguments")
                    if not isinstance(name, str) or not isinstance(arguments, str):
                        raise LLMError("Invalid tool call description")
                    clean_calls.append(
                        {
                            "id": str(call.get("id") or ""),
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    )
                item["tool_calls"] = clean_calls
            result.append(item)
        elif role == "tool":
            content = message.get("content")
            call_id = message.get("tool_call_id")
            if not isinstance(content, str) or not isinstance(call_id, str):
                raise LLMError("Invalid tool result")
            result.append({"role": "tool", "tool_call_id": call_id, "content": content})
        else:
            raise LLMError(f"Invalid message role: {role!r}")
    return result


class LLMClient:
    def __init__(self, config: Config) -> None:
        self._model = config.deepseek_model
        self._max_tokens = config.llm_max_tokens
        self._client = AsyncOpenAI(
            api_key=config.deepseek_api_key,
            base_url=config.deepseek_base_url,
            timeout=config.llm_timeout,
            max_retries=config.llm_max_retries,
        )

    async def close(self) -> None:
        await self._client.close()

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        clean_messages = _sanitize_outgoing_messages(messages)
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs["tools"] = tools
            # Use "none" for the final call after the round limit is reached:
            # tool schemas stay in the prefix, but no tool can be called now.
            kwargs["tool_choice"] = tool_choice
        if self._max_tokens is not None:
            kwargs["max_tokens"] = self._max_tokens
        # Disable the provider-side reasoning mode explicitly for every request.
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=clean_messages,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - log and re-raise without secrets
            raise LLMError(f"DeepSeek API error: {type(exc).__name__}: {exc}") from exc

        if not response.choices:
            raise LLMError("DeepSeek API returned a response without choices")
        choice_message = response.choices[0].message

        # If the selected model still enabled reasoning, do not use or store it:
        # this signals a wrong model configuration.
        reasoning = getattr(choice_message, "reasoning_content", None)
        if not reasoning:
            # Some SDK versions keep unknown fields only in model_extra.
            extra = getattr(choice_message, "model_extra", None)
            if isinstance(extra, dict):
                reasoning = extra.get("reasoning_content")
        if reasoning:
            raise LLMError(
                "The model returned reasoning_content. Choose a non-reasoning model "
                "or disable reasoning in its settings at the provider."
            )

        content = choice_message.content
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise LLMError("DeepSeek API returned non-text content")
        assistant: dict[str, Any] = {"role": "assistant", "content": content}

        raw_calls = getattr(choice_message, "tool_calls", None) or []
        calls: list[dict[str, Any]] = []
        for call in raw_calls:
            call_type = getattr(call, "type", None)
            if call_type != "function":
                raise LLMError(f"DeepSeek API returned an unsupported call type: {call_type!r}")
            function = getattr(call, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            if not isinstance(name, str) or not isinstance(arguments, str):
                raise LLMError("DeepSeek API returned an invalid function call")
            calls.append(
                {
                    "id": str(getattr(call, "id", "") or ""),
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        if calls:
            assistant["tool_calls"] = calls

        usage = getattr(response, "usage", None)
        if usage is not None:
            LOG.debug(
                "LLM usage: prompt=%s completion=%s cached=%s",
                getattr(usage, "prompt_tokens", None),
                getattr(usage, "completion_tokens", None),
                getattr(usage, "prompt_cache_hit_tokens", None),
            )
        return assistant


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _schema(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties or {},
        "additionalProperties": False,
    }
    if required:
        parameters["required"] = required
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def build_tool_schemas(config: Config) -> list[dict[str, Any]]:
    history_limit_description = (
        f"Number of new messages to return, from 1 to {config.history_max_messages}. "
        f"Default is {min(DEFAULT_HISTORY_LIMIT, config.history_max_messages)}."
    )
    path_description = (
        "Path relative to the memory directory (for example notes/example.md). "
        "Absolute paths and paths outside memory/ are forbidden."
    )
    return [
        _schema(
            "read_history",
            "Reads the history of the current channel through the Discord API, strictly older than the message "
            "you are currently answering. Messages of the current day that are already known "
            "are dropped before reaching the context. New "
            "messages are saved to the current day's file immediately and returned once, "
            "from oldest to newest. If the result contains before_message_id, pass it "
            "to the next call to continue with older messages. "
            + history_limit_description,
            {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": config.history_max_messages,
                    "description": history_limit_description,
                },
                "before_message_id": {
                    "type": "string",
                    "description": "Optional message ID: read only what is older than it.",
                },
            },
        ),
        _schema(
            "read",
            "Reads a UTF-8 file or lists a directory inside the memory directory. "
            "Paths are relative to memory/ and must stay inside it; absolute paths are forbidden. "
            "When the path is a directory, returns its entries (directories end with '/'). "
            "When the path is a file, returns its lines with line numbers. Use offset and limit "
            "for long files.",
            {
                "filePath": {"type": "string", "description": path_description},
                "offset": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional 1-based line number to start reading from.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum number of lines to return.",
                },
            },
            ["filePath"],
        ),
        _schema(
            "write",
            "Creates or completely replaces a UTF-8 file inside the memory directory. "
            "Paths are relative to memory/ and must stay inside it; absolute paths are forbidden. "
            "Missing parent directories are created. The path must not be a directory. "
            f"The maximum file size is {config.max_document_chars} characters.",
            {
                "filePath": {"type": "string", "description": path_description},
                "content": {"type": "string", "description": "Full text of the file."},
            },
            ["filePath", "content"],
        ),
        _schema(
            "edit",
            "Replaces an exact text fragment in a file inside the memory directory. "
            "Paths are relative to memory/ and must stay inside it; absolute paths are forbidden. "
            "The path must be an existing file, not a directory. oldString must occur exactly "
            "once unless replaceAll is true. Read the file before editing it.",
            {
                "filePath": {"type": "string", "description": path_description},
                "oldString": {
                    "type": "string",
                    "description": "Exact text to replace. Must be non-empty.",
                },
                "newString": {
                    "type": "string",
                    "description": "Replacement text. May be empty to delete text.",
                },
                "replaceAll": {
                    "type": "boolean",
                    "description": "Replace every occurrence instead of requiring exactly one.",
                },
            },
            ["filePath", "oldString", "newString"],
        ),
        _schema(
            "grep",
            "Searches text files inside the memory directory with a regular expression. "
            "Paths are relative to memory/ and must stay inside it; absolute paths are forbidden. "
            "Returns matching lines as path:line: text.",
            {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Optional relative file or directory to search; default is the memory root '.'.",
                },
                "include": {
                    "type": "string",
                    "description": "Optional glob filter, for example '*.md'.",
                },
            },
            ["pattern"],
        ),
    ]


@dataclass(frozen=True)
class ToolContext:
    channel: Any
    guild: discord.Guild | None
    author: Any
    day: date
    # Live messages of this channel that are already queued but not yet
    # processed. read_history must not steal them from their own turn.
    pending_live_ids: set[int]
    # ID of the message that started the turn. History is read only strictly
    # older than it: newer messages belong to later turns.
    history_anchor_id: int


class Toolbox:
    def __init__(self, bot: "ShadeBot", store: FileStore, config: Config) -> None:
        self.bot = bot
        self.store = store
        self.config = config
        self._handlers: dict[str, Callable[[dict[str, Any], ToolContext], Awaitable[str]]] = {
            "read_history": self._read_history,
            "read": self._read,
            "write": self._write,
            "edit": self._edit,
            "grep": self._grep,
        }

    async def execute(self, name: str, args: dict[str, Any], ctx: ToolContext) -> str:
        handler = self._handlers.get(name)
        if handler is None:
            raise ToolError(f"Unknown tool: {name}")
        try:
            return await handler(args, ctx)
        except StorageError as exc:
            raise ToolError(f"Storage error: {exc}") from exc

    # ----- memory tool arguments -------------------------------------------

    @staticmethod
    def _required_path(args: dict[str, Any], primary: str = "filePath") -> str:
        value = args.get(primary)
        if value is None and primary == "filePath":
            value = args.get("path")
        if not isinstance(value, str) or not value.strip():
            raise ToolError(f"Parameter {primary!r} must be a non-empty string.")
        return value.strip()

    @staticmethod
    def _optional_positive_int(args: dict[str, Any], name: str) -> int | None:
        value = args.get(name)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ToolError(f"Parameter {name!r} must be a positive integer.")
        return value

    def _required_content(self, args: dict[str, Any]) -> str:
        value = args.get("content")
        if not isinstance(value, str):
            raise ToolError("Parameter 'content' must be a string.")
        if len(value) > self.config.max_document_chars:
            raise ToolError(
                f"File is too large: {len(value)} characters with a limit "
                f"of {self.config.max_document_chars}. Shorten the text."
            )
        return value

    # ----- memory tools -----------------------------------------------------

    async def _read(self, args: dict[str, Any], ctx: ToolContext) -> str:
        del ctx
        raw_path = self._required_path(args)
        offset = self._optional_positive_int(args, "offset")
        limit = self._optional_positive_int(args, "limit")
        return await self.store.memory_read(raw_path, offset, limit)

    async def _write(self, args: dict[str, Any], ctx: ToolContext) -> str:
        del ctx
        raw_path = self._required_path(args)
        content = self._required_content(args)
        relative, size = await self.store.memory_write(raw_path, content)
        return f"Wrote {size} characters to {relative}."

    async def _edit(self, args: dict[str, Any], ctx: ToolContext) -> str:
        del ctx
        raw_path = self._required_path(args)
        old_string = args.get("oldString")
        new_string = args.get("newString")
        if not isinstance(old_string, str) or old_string == "":
            raise ToolError("Parameter 'oldString' must be a non-empty string.")
        if not isinstance(new_string, str):
            raise ToolError("Parameter 'newString' must be a string.")
        replace_all = args.get("replaceAll", False)
        if not isinstance(replace_all, bool):
            raise ToolError("Parameter 'replaceAll' must be a boolean.")
        relative, replacements = await self.store.memory_edit(
            raw_path, old_string, new_string, replace_all
        )
        return f"Edited {relative} ({replacements} replacement(s))."

    async def _grep(self, args: dict[str, Any], ctx: ToolContext) -> str:
        del ctx
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or pattern == "":
            raise ToolError("Parameter 'pattern' must be a non-empty string.")
        raw_path = args.get("path")
        if raw_path is None:
            raw_path = "."
        elif not isinstance(raw_path, str) or not raw_path.strip():
            raise ToolError("Parameter 'path' must be a non-empty string.")
        include = args.get("include")
        if include is not None and not isinstance(include, str):
            raise ToolError("Parameter 'include' must be a string.")
        if isinstance(include, str) and not include.strip():
            include = None
        return await self.store.memory_grep(pattern, raw_path, include)

    # ----- history ----------------------------------------------------------

    async def _read_history(self, args: dict[str, Any], ctx: ToolContext) -> str:
        limit = args.get("limit", min(DEFAULT_HISTORY_LIMIT, self.config.history_max_messages))
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ToolError("Parameter 'limit' must be an integer.")
        if not 1 <= limit <= self.config.history_max_messages:
            raise ToolError(
                f"Parameter 'limit' must be between 1 and {self.config.history_max_messages}."
            )

        # The first call reads history strictly older than the message that
        # started the turn: anything that arrives later is handled by its own turn.
        before_id = ctx.history_anchor_id
        before_raw = args.get("before_message_id")
        if before_raw is not None:
            if isinstance(before_raw, bool):
                raise ToolError("'before_message_id' must be a string with a numeric ID.")
            before_text = str(before_raw).strip()
            if not ID_RE.fullmatch(before_text):
                raise ToolError("'before_message_id' must be a numeric message ID.")
            before_id = min(int(before_text), ctx.history_anchor_id)
        before: discord.Object | None = discord.Object(id=before_id)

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
                raise ToolError(f"Failed to read channel history: {exc}") from exc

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

        accepted = await self.store.append_messages(ctx.channel.id, ctx.day, list(reversed(collected)))
        day_text = ctx.day.isoformat()

        lines = [
            f"Messages scanned in history: {scanned}.",
            f"New messages: {len(accepted)}. "
            f"They are already saved to context/{ctx.channel.id}/{day_text} and shown below once.",
        ]
        if accepted:
            lines.append("")
            lines.extend(render_record(record) for record in accepted)
        else:
            lines.append(
                "No new text messages: the scanned ones are already in the current "
                "day's context or contain no text."
            )
        lines.append("")
        if next_cursor is not None:
            lines.append(
                f"To continue with older messages, call read_history with "
                f'before_message_id="{next_cursor}".'
            )
        else:
            lines.append("The channel history has ended.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Discord bot, channel queues, and daily rotation
# ---------------------------------------------------------------------------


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


class ChannelRunner:
    """Sequential queue for a single channel.

    Messages and resets in one channel are processed one at a time, so
    read_history and regular messages cannot append to the same file at once.
    """

    def __init__(self, bot: "ShadeBot", channel: Any) -> None:
        self.bot = bot
        self.channel = channel
        self.session: Session | None = None
        self._queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=bot.config.channel_queue_max)
        self._reset_requested = False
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
        """Request a session reset before the next task.

        The flag is not lost even if the queue is full: in that case ResetJob
        is simply not enqueued, and the reset runs before the next task.
        """
        self._reset_requested = True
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
                if self._reset_requested:
                    self._reset_requested = False
                    self._handle_reset()
                if isinstance(job, ResetJob):
                    self._handle_reset()
                else:
                    # The message has started processing: its fate is now owned
                    # by this turn, not by read_history.
                    self._pending_live_ids.discard(int(job.message.id))
                    await self._handle_message(job.message)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - one failure must not kill the channel queue
                LOG.exception("Error processing the queue of channel %s", getattr(self.channel, "id", "?"))
            finally:
                self._queue.task_done()

    def _handle_reset(self) -> None:
        current_day = self.bot.current_day()
        if self.session is not None and self.session.day != current_day:
            old_day = self.session.day
            self.session = None
            LOG.info(
                "Channel %s: context for %s cleared, next file is %s",
                getattr(self.channel, "id", "?"),
                old_day.isoformat(),
                current_day.isoformat(),
            )

    async def _ensure_session(self, day: date) -> Session:
        if self.session is not None and self.session.day == day:
            return self.session
        context_text = await self.bot.store.load_context(self.channel.id, day)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.bot.system_prompt}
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
        session = await self._ensure_session(day)
        record = record_from_message(message, self.bot.config.timezone)
        if record is None:
            return

        accepted = await self.bot.store.append_messages(self.channel.id, day, [record])
        if not accepted:
            # The message was already read through read_history and is already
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
            guild=getattr(self.channel, "guild", None),
            author=source_message.author,
            day=session.day,
            pending_live_ids=self._pending_live_ids,
            history_anchor_id=int(source_message.id),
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


class ShadeBot(discord.Client):
    def __init__(self, config: Config) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(intents=intents)
        self.config = config
        self.store = FileStore(config.data_dir, config.max_document_chars)
        self.llm = LLMClient(config)
        self.toolbox = Toolbox(self, self.store, config)
        self.tools = build_tool_schemas(config)
        self.system_prompt = build_system_prompt(config.reset_hour, config.data_dir)
        self.runners: dict[int, ChannelRunner] = {}
        self._reset_task: asyncio.Task[None] | None = None
        self._shade_closed = False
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
        if not self._is_addressed_to_bot(message.content):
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

    def _is_addressed_to_bot(self, content: str) -> bool:
        """Accept only messages that start with the bot name or a bot mention."""
        if TRIGGER_NAME_RE.match(content):
            return True
        if self.user is None:
            return False
        user_id = self.user.id
        return content.startswith(f"<@{user_id}>") or content.startswith(f"<@!{user_id}>")

    @staticmethod
    def _tool_notice_target(name: str, args: dict[str, Any]) -> str:
        if name == "grep":
            value = args.get("path")
            target = value if isinstance(value, str) and value.strip() else "."
        elif name in {"read", "write", "edit"}:
            value = args.get("filePath")
            if value is None:
                value = args.get("path")
            target = value if isinstance(value, str) and value.strip() else "?"
        else:
            target = "history"
        # Keep the notice on one short line; never include file contents.
        target = " ".join(str(target).splitlines()).strip()
        if not target:
            target = "?"
        return target[:200]

    async def _send_tool_notice(
        self, name: str, args: dict[str, Any], ctx: ToolContext
    ) -> None:
        if name not in {"read", "write", "edit", "grep"}:
            return
        channel = getattr(ctx, "channel", None)
        if channel is None:
            return
        send = getattr(channel, "send", None)
        if send is None:
            return
        notice = f"-# {name} {self._tool_notice_target(name, args)}"
        try:
            try:
                await send(notice, allowed_mentions=discord.AllowedMentions.none())
            except TypeError:
                await send(notice)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a notice failure must not break the tool
            LOG.debug("Failed to send tool notice for %s", name, exc_info=True)

    async def execute_tool(
        self, name: str, raw_arguments: str, ctx: ToolContext
    ) -> str:
        try:
            args = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError:
            return "Error: tool arguments are not valid JSON."
        if not isinstance(args, dict):
            return "Error: tool arguments must be a JSON object."
        await self._send_tool_notice(name, args, ctx)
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
        if self._shade_closed:
            return
        self._shade_closed = True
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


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
