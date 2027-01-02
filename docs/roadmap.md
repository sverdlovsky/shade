# Shade Roadmap

This document lists work that is not part of the current implementation.

## Chat and memory features

- Runtime system prompt reload and character switching: reload `DATA_DIR/prompts/default.md` (or reload it through `load_system_prompt`) immediately without waiting for a new session or restarting the bot. Currently the prompt is rendered when a session is created.
- Synchronizing title file edits with existing Discord roles (updating role name or owner and removing roles); `create_title` currently handles only creating a new role and assigning it to its owner.
- Copying evidence to a dedicated channel and saving the resulting link.
- Restricting the channels where the bot replies or adding optional extra trigger words.
- A full-text index over notes and past days as a derived SQLite database.
- Document revisions or targeted patch operations to protect against overwriting between channels.
- A token budget for a long day and/or summarization without changing the already sent prefix.
- Slash commands and old mechanics.

## Component rewrites

- Rewrite storage-heavy components, starting with `FileStore`, in Rust. The storage facade in `src/storage/store.py` should remain the boundary between Python application code and the storage implementation.
