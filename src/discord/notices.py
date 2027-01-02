from __future__ import annotations

from typing import Any
import asyncio
import logging
import posixpath

import discord

LOG = logging.getLogger('shade')

NOTICE_TOOLS = {'history', 'context', 'create_title', 'read', 'write', 'edit', 'grep'}
MUTED_NOTICE_DIRECTORIES = {'users', 'notes', 'requests'}


def _notice_path(name: str, args: dict[str, Any]) -> str | None:
    if name == 'grep':
        value = args.get('path')
        return value if isinstance(value, str) and value.strip() else '.'
    if name in {'read', 'write', 'edit'}:
        value = args.get('filePath')
        if value is None:
            value = args.get('path')
        return value if isinstance(value, str) else None
    return None


def _is_muted_notice(name: str, args: dict[str, Any]) -> bool:
    path = _notice_path(name, args)
    if path is None:
        return False
    normalized = posixpath.normpath(path.strip().replace('\\', '/'))
    parts = [part for part in normalized.split('/') if part and part != '.']
    return bool(parts) and parts[0] in MUTED_NOTICE_DIRECTORIES


def _notice_part(value: Any, fallback: str = '?') -> str:
    if value is None:
        return fallback
    # Keep the notice on one short line; never include file contents.
    text = ' '.join(str(value).splitlines()).strip()
    return (text or fallback)[:200]


def format_tool_notice(name: str, args: dict[str, Any]) -> str:
    match name:
        case 'context':
            return f'-# context {_notice_part(args.get("date"))}'
        case 'create_title':
            return f'-# create_title {_notice_part(args.get("name"))}'
        case 'grep':
            target = _notice_path(name, args) or '.'
            pattern = args.get('pattern')
            return (
                f'-# grep {_notice_part(target, ".")} '
                f'pattern="{_notice_part(pattern, "?")}"'
            )
        case 'read' | 'write' | 'edit':
            path = _notice_path(name, args)
            return f'-# {name} {_notice_part(path)}'
        case 'history':
            return f'-# history {_notice_part(args.get("limit", 20))}'
        case _:
            return '-# unknown_tool'


async def send_tool_notice(channel: Any, name: str, args: dict[str, Any]) -> None:
    if name not in NOTICE_TOOLS or _is_muted_notice(name, args):
        return
    send = getattr(channel, 'send', None)
    if send is None:
        return
    try:
        notice = format_tool_notice(name, args)
        try:
            await send(notice, allowed_mentions=discord.AllowedMentions.none())
        except TypeError:
            await send(notice)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - a notice failure must not break the tool
        LOG.warning('Failed to send tool notice for %s', name, exc_info=True)
