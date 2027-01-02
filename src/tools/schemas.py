from __future__ import annotations

from typing import Any

from src.shade.config import Config
from src.tools.history import DEFAULT_HISTORY_LIMIT

PATH_POLICY = (
    'Paths are relative to memory/ and must stay inside it; absolute paths are forbidden.'
)


def _schema(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': properties or {},
        'additionalProperties': False,
    }
    if required:
        parameters['required'] = required
    return {
        'type': 'function',
        'function': {'name': name, 'description': description, 'parameters': parameters},
    }


def build_tool_schemas(config: Config) -> list[dict[str, Any]]:
    history_limit_description = (
        f'Number of messages to read from Discord channel history, from 1 to '
        f'{config.history_max_messages}. '
        f'Default is {min(DEFAULT_HISTORY_LIMIT, config.history_max_messages)}.'
    )
    path_description = (
        'Path relative to the memory directory (for example notes/example.md). '
        'Absolute paths and paths outside memory/ are forbidden.'
    )
    return [
        _schema(
            'history',
            'Reads up to limit messages of the current channel history through the Discord API, '
            'strictly older than the message you are currently answering. Messages that are '
            'already known are dropped before reaching the context. New messages are saved '
            'to the current day\'s file and returned once, from oldest to newest. If the result '
            'contains before_message_id, pass it to the next call to continue with older '
            'messages. ' + history_limit_description,
            {
                'limit': {
                    'type': 'integer',
                    'minimum': 1,
                    'maximum': config.history_max_messages,
                    'description': history_limit_description,
                },
                'before_message_id': {
                    'type': 'string',
                    'description': 'Optional message ID: read only what is older than it.',
                },
            },
        ),
        _schema(
            'context',
            'Reads the saved conversation context of the current channel for a specific memory day. '
            'The channel is determined by the current message and cannot be chosen by the model. '
            'Returns the stored TSV lines for that date, or a message when there is no saved context.',
            {
                'date': {
                    'type': 'string',
                    'description': 'Memory day date in YYYY-MM-DD format.',
                },
            },
            ['date'],
        ),
        _schema(
            'create_title',
            'Creates a new Discord role for a title in the current guild with no permissions at the end '
            'of the role list and assigns it to the owner. Returns the new role ID. '
            'Use read, write or edit separately to save the title file in memory.',
            {
                'name': {
                    'type': 'string',
                    'description': 'Title name. Spaces are allowed.',
                },
                'color': {
                    'type': 'string',
                    'description': 'Role color as HTML hex without #, for example ff5500.',
                },
                'owner': {
                    'type': 'string',
                    'description': 'Discord user ID or mention of the title owner.',
                },
            },
            ['name', 'color', 'owner'],
        ),
        _schema(
            'read',
            'Reads a UTF-8 file or lists a directory inside the memory directory. '
            + PATH_POLICY
            + ' When the path is a directory, returns its entries (directories end with "/"). '
            'When the path is a file, returns its lines with line numbers. Use offset and limit '
            'for long files.',
            {
                'filePath': {'type': 'string', 'description': path_description},
                'offset': {
                    'type': 'integer',
                    'minimum': 1,
                    'description': 'Optional 1-based line number to start reading from.',
                },
                'limit': {
                    'type': 'integer',
                    'minimum': 1,
                    'description': 'Optional maximum number of lines to return.',
                },
            },
            ['filePath'],
        ),
        _schema(
            'write',
            'Creates or completely replaces a UTF-8 file inside the memory directory. '
            + PATH_POLICY
            + ' All parent directories for the file are created automatically, even if they do not '
            'exist (for example, writing titles/foo.md creates titles/ automatically). '
            'The path must not be a directory. '
            f'The maximum file size is {config.max_document_chars} characters.',
            {
                'filePath': {'type': 'string', 'description': path_description},
                'content': {'type': 'string', 'description': 'Full text of the file.'},
            },
            ['filePath', 'content'],
        ),
        _schema(
            'edit',
            'Replaces an exact text fragment in a file inside the memory directory. '
            + PATH_POLICY
            + ' The path must be an existing file, not a directory. oldString must occur exactly '
            'once unless replaceAll is true. Read the file before editing it.',
            {
                'filePath': {'type': 'string', 'description': path_description},
                'oldString': {
                    'type': 'string',
                    'description': 'Exact text to replace. Must be non-empty.',
                },
                'newString': {
                    'type': 'string',
                    'description': 'Replacement text. May be empty to delete text.',
                },
                'replaceAll': {
                    'type': 'boolean',
                    'description': 'Replace every occurrence instead of requiring exactly one.',
                },
            },
            ['filePath', 'oldString', 'newString'],
        ),
        _schema(
            'grep',
            'Searches text files inside the memory directory with a regular expression. '
            + PATH_POLICY
            + ' Returns matching lines as path:line: text.',
            {
                'pattern': {
                    'type': 'string',
                    'description': 'Regular expression to search for.',
                },
                'path': {
                    'type': 'string',
                    'description': 'Optional relative file or directory to search; default is the memory root ".".',
                },
                'include': {
                    'type': 'string',
                    'description': 'Optional glob filter, for example "*.md".',
                },
            },
            ['pattern'],
        ),
    ]
