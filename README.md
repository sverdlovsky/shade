# Shade

Discord bot built on `discord.py` that talks through the DeepSeek API and keeps long-term memory in local files.

## Features

- In guild channels, replies only when a message starts with its name (`shade` or the Russian spelling of the name) or with a mention of the bot. In direct messages, replies to any text message.
- Replies in the language of the person it is talking to.
- Keeps the working conversation context in memory and resets it at `04:00` in the `TIMEZONE` time zone.
- Writes messages to `DATA_DIR/context/<channel_id>/<YYYY-MM-DD>` in the format `HH:MM:SS.fffff<TAB>username<TAB>text`; live messages and replies are appended directly, while `history` merges, sorts and rewrites the current day file.
- Isolates conversation contexts per channel: each channel has its own session, file and seen-message set. The `context` tool reads the current channel's context for a requested date and cannot choose another channel.
- Gives the model these tools:
  - `history` reads up to `limit` channel messages strictly older than the current message, drops messages already in the context, merges the remaining ones into the current day file sorted by time and returns only the new messages once; pending live messages are excluded;
  - `context` returns the saved context of the current channel for a date in `YYYY-MM-DD` format;
  - `create_title` creates a new Discord role with no permissions at the end of the role list, assigns it to the owner and returns the new role ID;
  - `read`, `write`, `edit`, and `grep` work with files and directories only inside `DATA_DIR/memory/`, using relative paths (absolute paths and escapes are rejected); the whole memory directory is managed by the model;
  - each tool call is announced in the channel as a small gray line before the tool starts, such as `-# read titles/833012819867467786.md`, `-# history 10`, `-# context 2026-12-29`, `-# create_title Example` or `-# grep titles pattern="^# "`; actions inside `users/`, `notes/` and `requests/` are not announced.
- Loads its system prompt from `DATA_DIR/prompts/default.md` (`{hour}` is replaced with the configured reset hour and `{date}` with the current memory day date).
- Records memory only by its own judgment; it does not write memory just because a user asks it to.
- Does not use reasoning, images or other modalities: text and function calling only.
- Limits token use: history limits, document size, tool rounds, per-user message rate and channel queue length.
- Stores all data locally, without S3 or an external database.

See [docs/README.md](docs/README.md) for details and rationale. The entry point is `bot.py`; application code is split into packages under `src/`.

## Running

Requires Python 3.11+.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# fill in .env
set -a
. ./.env
set +a
python bot.py
```

The `.env` file is not read automatically: the bot takes settings only from environment variables. You can also pass them through systemd, Docker or another secret manager.

### Environment variables

Required:

| Variable | Purpose |
|---|---|
| `DISCORD_TOKEN` | Bot token from the Discord Developer Portal |
| `DEEPSEEK_API_KEY` | DeepSeek API key |
| `DEEPSEEK_MODEL` | Exact ID of a text model with function calling support and the `thinking` disabled flag |

Other parameters and default values are listed in [.env.example](.env.example) and in the documentation.

### Discord setup

In the Discord Developer Portal, enable these privileged intents for the application:

- **Message Content Intent** - without it the bot cannot see message text;
- **Server Members Intent** - enabled so member data is available to the bot.

The bot needs these permissions: View Channels, Read Message History, Send Messages and Manage Roles. For reading history and replying in a specific channel, it must have these permissions in that channel. Creating and assigning title roles also requires the bot role to be above the managed role position in the server role list.

In guild channels the bot replies only when a text message starts with `shade`, the Russian spelling of the name, or a mention of the bot (`<@bot_id>` or `<@!bot_id>`). The name must be followed by the end of the message or a non-word character, so `shade, hello` and `shade` trigger the bot while `shades` does not. In direct messages the bot replies to any text message from a user. The trigger text stays in the saved message. Messages from other bots, guild messages without a trigger, empty text and attachments without text are ignored. There are no slash commands yet.

### Model

`DEEPSEEK_MODEL` must point to a DeepSeek text model that supports tool calling and the `thinking` disabled flag. The adapter sends only text messages and function schemas, explicitly disables thinking with `extra_body={"thinking": {"type": "disabled"}}` on every request, and rejects a response if the provider still returns `reasoning_content`.

## Data

By default everything lives in `./data` (`DATA_DIR`):

```mermaid
flowchart TD
    DATA[DATA_DIR] --> PROMPTS[prompts/default.md - system prompt]
    DATA --> CONTEXT[context/channel_id/YYYY-MM-DD - TSV maintained by the bot]
    DATA --> MEMORY[memory/ - fully managed by the model tools]
    MEMORY --> USERS[users/user_id.md]
    MEMORY --> TITLES[titles/role_id.md]
    MEMORY --> NOTES[notes/key.md]
    MEMORY --> REQUESTS[requests/]
```

Context files live under `DATA_DIR/context/` outside the memory directory. The model reads the current channel's context through the dedicated `context` tool by date; the memory file tools cannot access context files directly and cannot see other channels. There is no service journal; the TSV file is the only on-disk conversation context. The model can create any directories and files under `memory/` through `read`, `write`, `edit`, and `grep`; `write` automatically creates all parent directories. See the documentation for details.

To back up the data, it is enough to save the whole `DATA_DIR` directory. S3 or another object store can be used only for backups, not as the live database.
