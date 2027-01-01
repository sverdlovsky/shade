from __future__ import annotations

from pathlib import Path
from typing import Any
import fnmatch
import os
import re

from src.shade.errors import StorageError, ToolError
from src.storage.paths import atomic_write_text, is_within

GREP_MAX_MATCHES = 200


class MemoryStore:
    """Typed file operations available to the model's memory tools.

    All methods here are synchronous and are called through the shared disk
    actor. Paths are always relative to the memory root, and the whole memory
    directory is managed by the model.
    """

    def __init__(self, root: Path, max_document_chars: int) -> None:
        self.root = root
        self.max_document_chars = max_document_chars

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
        candidate = (self.root / normalized).resolve(strict=False)
        if not is_within(candidate, self.root):
            raise ToolError("Path escapes the memory directory.")
        relative = "." if candidate == self.root else candidate.relative_to(self.root).as_posix()
        return candidate, relative

    def read(self, raw_path: str, offset: int | None, limit: int | None) -> str:
        path, relative = self._resolve_memory_path(raw_path)
        if not path.exists():
            raise ToolError(f"Path not found: {relative}")
        if path.is_dir():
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
                if not is_within(resolved, self.root):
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

    def write(self, raw_path: str, content: str) -> tuple[str, int]:
        if not isinstance(content, str):
            raise ToolError("Parameter 'content' must be a string.")
        if len(content) > self.max_document_chars:
            raise ToolError(
                f"File is too large: {len(content)} characters with a limit "
                f"of {self.max_document_chars}. Shorten the text."
            )
        path, relative = self._resolve_memory_path(raw_path)
        try:
            # Always make sure every parent directory exists.
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(f"Failed to create parent directories for {relative}: {exc}") from exc
        if path.exists() and path.is_dir():
            raise ToolError(f"Cannot write to a directory: {relative}")
        try:
            atomic_write_text(path, content)
        except OSError as exc:
            raise StorageError(f"Failed to write {relative}: {exc}") from exc
        return relative, len(content)

    def edit(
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

    def grep(self, pattern: str, raw_path: str, include: str | None) -> str:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"Invalid regular expression: {exc}") from exc
        target, relative = self._resolve_memory_path(raw_path)
        if not target.exists():
            raise ToolError(f"Path not found: {relative}")
        root = self.root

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
                    if directory.is_symlink() or not is_within(resolved_dir, root):
                        continue
                    kept_dirs.append(dirname)
                dirnames[:] = kept_dirs
                for filename in sorted(filenames):
                    candidate = Path(dirpath) / filename
                    try:
                        resolved_file = candidate.resolve(strict=False)
                    except OSError:
                        continue
                    if not is_within(resolved_file, root):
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
