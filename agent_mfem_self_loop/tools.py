"""Agent-MFEM Self-Loop local tools exposed through the existing Tool abstraction."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent_mfem.tools import Tool


DEFAULT_WORKSPACE_ENV = "AGENT_MFEM_SELF_LOOP_WORKSPACE"
ALLOW_DANGEROUS_ENV = "AGENT_MFEM_SELF_LOOP_ALLOW_DANGEROUS"
DEFAULT_MAX_OUTPUT_CHARS = 12000


def build_builtin_tools(workspace: str | Path | None = None) -> list[Tool]:
    """Return in-process tools with paths bounded to one workspace root."""
    return [
        BashTool(workspace),
        ListDirTool(workspace),
        FindFilesTool(workspace),
        SearchTextTool(workspace),
        ReadFileTool(workspace),
        WriteFileTool(workspace),
        AppendFileTool(workspace),
        ReplaceInFileTool(workspace),
    ]


class WorkspaceTool(Tool):
    """Base for tools that resolve paths inside a workspace root."""

    def __init__(self, workspace: str | Path | None = None) -> None:
        root = workspace or os.getenv(DEFAULT_WORKSPACE_ENV) or "."
        self.workspace = Path(root).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def resolve(self, path: str | Path = ".") -> Path:
        raw = Path(path or ".").expanduser()
        resolved = raw.resolve() if raw.is_absolute() else (self.workspace / raw).resolve()
        if not _is_relative_to(resolved, self.workspace):
            raise ValueError(f"path escapes workspace: {path}")
        return resolved

    def rel(self, path: Path) -> str:
        if path == self.workspace:
            return "."
        return path.relative_to(self.workspace).as_posix()


class BashArgs(BaseModel):
    command: str = Field(..., description="Bash command to run.")
    cwd: str = Field(".", description="Working directory relative to the workspace root.")
    timeout: int = Field(30, ge=1, le=120, description="Timeout in seconds.")
    max_output_chars: int = Field(
        DEFAULT_MAX_OUTPUT_CHARS,
        ge=1000,
        le=60000,
        description="Maximum characters kept for each stdout/stderr stream.",
    )


class BashTool(WorkspaceTool):
    name = "bash"
    description = (
        "Run a Bash command inside the workspace. Returns exit code, stdout and stderr. "
        "Use for tests, linters, builds, git inspection, and small shell utilities."
    )
    args_model = BashArgs

    async def run(self, args: BashArgs) -> dict[str, Any]:
        cwd = self.resolve(args.cwd)
        if not cwd.is_dir():
            raise NotADirectoryError(args.cwd)
        _reject_dangerous_command(args.command)
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                args.command,
                shell=True,
                executable="/bin/bash" if Path("/bin/bash").exists() else None,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            stdout, stdout_truncated = _truncate_text(proc.stdout, args.max_output_chars)
            stderr, stderr_truncated = _truncate_text(proc.stderr, args.max_output_chars)
            return {
                "command": args.command,
                "cwd": self.rel(cwd),
                "exit_code": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
            }
        except subprocess.TimeoutExpired as exc:
            stdout = _decode_timeout_stream(exc.stdout)
            stderr = _decode_timeout_stream(exc.stderr)
            stdout, stdout_truncated = _truncate_text(stdout, args.max_output_chars)
            stderr, stderr_truncated = _truncate_text(stderr, args.max_output_chars)
            return {
                "command": args.command,
                "cwd": self.rel(cwd),
                "exit_code": None,
                "timed_out": True,
                "timeout": args.timeout,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
            }


class ListDirArgs(BaseModel):
    path: str = Field(".", description="Directory path relative to workspace.")
    pattern: str | None = Field(None, description='Optional filename glob, e.g. "*.py".')
    recursive: bool = Field(False, description="Whether to recurse into child directories.")
    max_depth: int = Field(3, ge=1, le=12, description="Max recursion depth when recursive=true.")
    include_hidden: bool = Field(False, description="Include dotfiles and hidden directories.")
    max_entries: int = Field(200, ge=1, le=2000, description="Maximum entries returned.")


class ListDirTool(WorkspaceTool):
    name = "list_dir"
    description = "List files/directories inside workspace. Directories end with '/'."
    args_model = ListDirArgs

    async def run(self, args: ListDirArgs) -> dict[str, Any]:
        root = self.resolve(args.path)
        if not root.is_dir():
            raise NotADirectoryError(args.path)

        entries: list[str] = []
        iterator = root.rglob("*") if args.recursive else root.iterdir()
        for path in iterator:
            rel_to_root = path.relative_to(root)
            if args.recursive and len(rel_to_root.parts) > args.max_depth:
                continue
            if not args.include_hidden and _has_hidden_part(rel_to_root):
                continue
            if args.pattern and not fnmatch.fnmatch(path.name, args.pattern):
                continue
            rel = self.rel(path)
            entries.append(rel + ("/" if path.is_dir() else ""))
            if len(entries) >= args.max_entries:
                break
        return {
            "path": self.rel(root),
            "entries": sorted(entries),
            "truncated": len(entries) >= args.max_entries,
        }


class FindFilesArgs(BaseModel):
    pattern: str = Field(..., description='Glob pattern, e.g. "*.py" or "**/*.md".')
    path: str = Field(".", description="Directory path relative to workspace.")
    include_hidden: bool = Field(False, description="Include dotfiles and hidden directories.")
    max_results: int = Field(200, ge=1, le=2000, description="Maximum paths returned.")


class FindFilesTool(WorkspaceTool):
    name = "find_files"
    description = "Find files by glob pattern inside the workspace."
    args_model = FindFilesArgs

    async def run(self, args: FindFilesArgs) -> dict[str, Any]:
        root = self.resolve(args.path)
        if not root.is_dir():
            raise NotADirectoryError(args.path)
        iterator = root.rglob(args.pattern) if "**" in args.pattern else root.glob(args.pattern)
        matches: list[str] = []
        for path in iterator:
            rel_to_root = path.relative_to(root)
            if not args.include_hidden and _has_hidden_part(rel_to_root):
                continue
            matches.append(self.rel(path) + ("/" if path.is_dir() else ""))
            if len(matches) >= args.max_results:
                break
        return {
            "pattern": args.pattern,
            "matches": sorted(matches),
            "truncated": len(matches) >= args.max_results,
        }


class SearchTextArgs(BaseModel):
    pattern: str = Field(..., description="Text or regex pattern to search for.")
    path: str = Field(".", description="File or directory path relative to workspace.")
    glob: str | None = Field(None, description='Optional file glob filter, e.g. "*.py".')
    regex: bool = Field(True, description="Treat pattern as regex. If false, fixed-string search.")
    case_sensitive: bool = Field(True, description="Case-sensitive search.")
    max_results: int = Field(80, ge=1, le=1000, description="Maximum matching lines returned.")
    max_output_chars: int = Field(
        DEFAULT_MAX_OUTPUT_CHARS,
        ge=1000,
        le=60000,
        description="Maximum characters kept in returned match text.",
    )


class SearchTextTool(WorkspaceTool):
    name = "search_text"
    description = "Search text with ripgrep when available, with a Python fallback."
    args_model = SearchTextArgs

    async def run(self, args: SearchTextArgs) -> dict[str, Any]:
        root = self.resolve(args.path)
        if shutil.which("rg"):
            return await self._run_rg(args, root)
        return await self._run_python_search(args, root)

    async def _run_rg(self, args: SearchTextArgs, root: Path) -> dict[str, Any]:
        cmd = ["rg", "--line-number", "--no-heading", "--color", "never"]
        if not args.regex:
            cmd.append("-F")
        if not args.case_sensitive:
            cmd.append("-i")
        if args.glob:
            cmd.extend(["-g", args.glob])
        path_arg = self.rel(root)
        cmd.extend(["--", args.pattern, path_arg])
        proc = await asyncio.to_thread(
            subprocess.run,
            cmd,
            cwd=str(self.workspace),
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = proc.stdout.splitlines()
        selected = lines[: args.max_results]
        text, text_truncated = _truncate_text("\n".join(selected), args.max_output_chars)
        return {
            "engine": "rg",
            "exit_code": proc.returncode,
            "matches": text,
            "match_lines": len(lines),
            "results_truncated": len(lines) > len(selected),
            "output_truncated": text_truncated,
            "stderr": proc.stderr.strip(),
        }

    async def _run_python_search(self, args: SearchTextArgs, root: Path) -> dict[str, Any]:
        if args.regex:
            flags = 0 if args.case_sensitive else re.IGNORECASE
            compiled = re.compile(args.pattern, flags)

            def matches(line: str) -> bool:
                return compiled.search(line) is not None
        else:
            needle = args.pattern if args.case_sensitive else args.pattern.lower()

            def matches(line: str) -> bool:
                haystack = line if args.case_sensitive else line.lower()
                return needle in haystack

        paths = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
        out: list[str] = []
        for path in paths:
            if args.glob and not fnmatch.fnmatch(path.name, args.glob):
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for lineno, line in enumerate(lines, start=1):
                if matches(line):
                    out.append(f"{self.rel(path)}:{lineno}:{line}")
                    if len(out) >= args.max_results:
                        text, text_truncated = _truncate_text("\n".join(out), args.max_output_chars)
                        return {
                            "engine": "python",
                            "matches": text,
                            "match_lines": len(out),
                            "results_truncated": True,
                            "output_truncated": text_truncated,
                        }
        text, text_truncated = _truncate_text("\n".join(out), args.max_output_chars)
        return {
            "engine": "python",
            "matches": text,
            "match_lines": len(out),
            "results_truncated": False,
            "output_truncated": text_truncated,
        }


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Text file path relative to workspace.")
    offset: int = Field(1, ge=1, description="1-indexed line number to start from.")
    limit: int | None = Field(None, ge=1, description="Maximum lines to read. None reads to EOF.")
    max_chars: int = Field(
        20000,
        ge=1000,
        le=100000,
        description="Maximum characters returned after line numbering.",
    )


class ReadFileTool(WorkspaceTool):
    name = "read_file"
    description = (
        "Read a UTF-8 text file with line numbers. The line number prefix is metadata; "
        "do not copy it into edits."
    )
    args_model = ReadFileArgs

    async def run(self, args: ReadFileArgs) -> dict[str, Any]:
        path = self.resolve(args.path)
        if not path.is_file():
            raise FileNotFoundError(args.path)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = args.offset - 1
        if start >= len(lines):
            return {
                "path": self.rel(path),
                "content": "",
                "message": f"offset {args.offset} is past EOF; file has {len(lines)} lines",
            }
        end = len(lines) if args.limit is None else min(start + args.limit, len(lines))
        width = max(4, len(str(end)))
        numbered = "\n".join(f"{i + 1:>{width}}\t{lines[i]}" for i in range(start, end))
        text, truncated = _truncate_text(numbered, args.max_chars)
        return {
            "path": self.rel(path),
            "offset": args.offset,
            "end_line": end,
            "total_lines": len(lines),
            "content": text,
            "truncated": truncated,
        }


class WriteFileArgs(BaseModel):
    path: str = Field(..., description="Text file path relative to workspace.")
    content: str = Field(..., description="Full file content to write.")
    overwrite: bool = Field(True, description="Overwrite existing file when true.")


class WriteFileTool(WorkspaceTool):
    name = "write_file"
    description = "Create or overwrite a UTF-8 text file. Parent directories are created."
    args_model = WriteFileArgs

    async def run(self, args: WriteFileArgs) -> dict[str, Any]:
        path = self.resolve(args.path)
        if path.exists() and not args.overwrite:
            raise FileExistsError(args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content, encoding="utf-8")
        return {
            "path": self.rel(path),
            "bytes": len(args.content.encode("utf-8")),
            "lines": len(args.content.splitlines()),
        }


class AppendFileArgs(BaseModel):
    path: str = Field(..., description="Text file path relative to workspace.")
    content: str = Field(..., description="Text to append.")
    create: bool = Field(True, description="Create the file if it does not exist.")


class AppendFileTool(WorkspaceTool):
    name = "append_file"
    description = "Append UTF-8 text to a file. Parent directories are created when create=true."
    args_model = AppendFileArgs

    async def run(self, args: AppendFileArgs) -> dict[str, Any]:
        path = self.resolve(args.path)
        if not path.exists() and not args.create:
            raise FileNotFoundError(args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(args.content)
        return {
            "path": self.rel(path),
            "appended_bytes": len(args.content.encode("utf-8")),
        }


class ReplaceInFileArgs(BaseModel):
    path: str = Field(..., description="Text file path relative to workspace.")
    old: str = Field(..., description="Exact substring to replace.")
    new: str = Field(..., description="Replacement text.")
    replace_all: bool = Field(
        False,
        description="Replace all occurrences. If false, old must appear exactly once.",
    )


class ReplaceInFileTool(WorkspaceTool):
    name = "replace_in_file"
    description = (
        "Exact find-and-replace in a UTF-8 text file. By default the old text must be unique."
    )
    args_model = ReplaceInFileArgs

    async def run(self, args: ReplaceInFileArgs) -> dict[str, Any]:
        path = self.resolve(args.path)
        if not path.is_file():
            raise FileNotFoundError(args.path)
        text = path.read_text(encoding="utf-8", errors="replace")
        count = text.count(args.old)
        if count == 0:
            raise ValueError("old text not found")
        if count > 1 and not args.replace_all:
            raise ValueError(f"old text is not unique; found {count} occurrences")
        if args.replace_all:
            new_text = text.replace(args.old, args.new)
        else:
            new_text = text.replace(args.old, args.new, 1)
        path.write_text(new_text, encoding="utf-8")
        return {
            "path": self.rel(path),
            "replacements": count if args.replace_all else 1,
            "bytes": len(new_text.encode("utf-8")),
        }


_DANGEROUS_PATTERNS = [
    re.compile(r"(^|[;&|]\s*)sudo\b"),
    re.compile(r"\brm\s+-[^\n;]*r[^\n;]*f[^\n;]*(/|~|\$HOME|\*)"),
    re.compile(r"\bgit\s+reset\s+--hard\b"),
    re.compile(r"\bgit\s+clean\s+-[^\n;]*f"),
    re.compile(r"\bdd\s+.*\bof=/dev/"),
    re.compile(r"\bmkfs(\.|\s|$)"),
    re.compile(r":\s*\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;"),
]


def _reject_dangerous_command(command: str) -> None:
    if os.getenv(ALLOW_DANGEROUS_ENV, "").strip().lower() in {"1", "true", "yes"}:
        return
    for pattern in _DANGEROUS_PATTERNS:
        if pattern.search(command):
            raise ValueError(
                f"refusing dangerous command; set {ALLOW_DANGEROUS_ENV}=1 to allow it"
            )


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _has_hidden_part(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    marker = f"\n...[{len(text) - limit} chars truncated]...\n"
    keep = max(0, limit - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:], True


def _decode_timeout_stream(stream: bytes | str | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return stream
