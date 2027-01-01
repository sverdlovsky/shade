from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import os

from src.shade.errors import ConfigError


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
    deepseek_timeout: float
    deepseek_max_retries: int
    deepseek_max_tokens: int | None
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
            deepseek_timeout=_env_float("DEEPSEEK_TIMEOUT", 120.0, minimum=1.0),
            deepseek_max_retries=_env_int("DEEPSEEK_MAX_RETRIES", 2, minimum=0, maximum=10),
            deepseek_max_tokens=_env_optional_int("DEEPSEEK_MAX_TOKENS", minimum=1),
            user_rate_limit_messages=_env_int("USER_RATE_LIMIT_MESSAGES", 10, minimum=1, maximum=1000),
            user_rate_limit_window=_env_float("USER_RATE_LIMIT_WINDOW", 30.0, minimum=1.0),
            channel_queue_max=_env_int("CHANNEL_QUEUE_MAX", 20, minimum=1, maximum=1000),
        )
