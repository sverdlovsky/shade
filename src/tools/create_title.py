from __future__ import annotations

from typing import Any
import re

import discord

from src.messages.records import ID_RE
from src.shade.errors import ToolError
from src.tools.context import ToolContext

COLOR_RE = re.compile(r'^[0-9A-Fa-f]{6}$')


def _owner_id(raw_owner: Any) -> int:
    if isinstance(raw_owner, int) and not isinstance(raw_owner, bool):
        owner_text = str(raw_owner)
    elif isinstance(raw_owner, str):
        owner_text = raw_owner.strip()
        if owner_text.startswith('<@') and owner_text.endswith('>'):
            owner_text = owner_text[2:-1]
            if owner_text.startswith('!'):
                owner_text = owner_text[1:]
    else:
        raise ToolError("Parameter 'owner' must be a Discord user ID or mention.")
    if not ID_RE.fullmatch(owner_text):
        raise ToolError("Parameter 'owner' must be a Discord user ID or mention.")
    return int(owner_text)


class CreateTitleTool:
    '''Implementation of the create_title tool.'''

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        raw_name = args.get('name')
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ToolError("Parameter 'name' must be a non-empty string.")
        name = raw_name.strip()
        if len(name) > 100:
            raise ToolError("Parameter 'name' must be at most 100 characters long.")

        raw_color = args.get('color')
        if not isinstance(raw_color, str) or not COLOR_RE.fullmatch(raw_color.strip()):
            raise ToolError(
                "Parameter 'color' must be a 6-digit hexadecimal color without '#'."
            )
        color = int(raw_color.strip(), 16)

        owner_id = _owner_id(args.get('owner'))
        guild = getattr(ctx.channel, 'guild', None)
        if guild is None:
            raise ToolError('Title roles can only be created in a guild channel.')

        try:
            member = guild.get_member(owner_id)
            if member is None:
                member = await guild.fetch_member(owner_id)
        except discord.HTTPException as exc:
            raise ToolError(f'Failed to find the owner in this guild: {exc}') from exc

        try:
            role = await guild.create_role(name=name, colour=discord.Colour(color))
        except discord.HTTPException as exc:
            raise ToolError(f'Failed to create the title role: {exc}') from exc

        try:
            await member.add_roles(role)
        except discord.HTTPException as exc:
            raise ToolError(
                f'Role {role.id} was created but assigning it to the owner failed: {exc}'
            ) from exc

        return str(role.id)
