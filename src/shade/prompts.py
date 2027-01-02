from __future__ import annotations

from datetime import date
from pathlib import Path
import logging

from src.shade.errors import ConfigError

LOG = logging.getLogger('shade')

SYSTEM_PROMPT_RELATIVE_PATH = Path('prompts') / 'default.md'
DEFAULT_SYSTEM_PROMPT = (
    'You are Shade, a text-only participant in a Discord server. '
    'Use the read, write, edit, and grep tools only for files inside your memory '
    'directory, with paths relative to it. write creates all parent directories '
    'automatically, so you can create files such as titles/example.md even if the '
    'directory does not exist yet. Use the context tool to read the current '
    'channel\'s saved conversation for a specific memory day by date. '
    'The current memory day date is {date}.'
)


def load_system_prompt(data_dir: Path, reset_hour: int, current_day: date) -> str:
    '''
    Load the system prompt from DATA_DIR/prompts/default.md.

    The prompt is rendered when a session is created. Supported placeholders:
    {hour} for the configured reset hour and {date} for the current memory day
    date in YYYY-MM-DD format.
    '''
    path = data_dir / SYSTEM_PROMPT_RELATIVE_PATH
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        LOG.warning('System prompt file not found: %s; using the fallback prompt', path)
        text = DEFAULT_SYSTEM_PROMPT
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f'Failed to read system prompt {path}: {exc}') from exc
    if not text.strip():
        LOG.warning('System prompt file is empty: %s; using the fallback prompt', path)
        text = DEFAULT_SYSTEM_PROMPT
    return (
        text.replace('{hour}', f'{reset_hour:02d}')
        .replace('{date}', current_day.isoformat())
    )
