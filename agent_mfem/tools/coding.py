"""Coding-agent tools: file IO + g++ compile + executable run.

Sandbox: all paths are resolved against WORKSPACE (default ``./workspace``,
overridable via ``AGENT_WORKSPACE`` env var). Paths that escape the
workspace are rejected. ``run_exec`` has a fixed timeout.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from agent_mfem.tools.base import Tool

WORKSPACE = Path(os.getenv("AGENT_WORKSPACE", "./workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)
RUN_TIMEOUT = 60
COMPILE_TIMEOUT = 30


def _resolve(rel: str) -> Path:
    p = (WORKSPACE / rel).resolve()
    if p != WORKSPACE and WORKSPACE not in p.parents:
        raise ValueError(f"path escapes workspace: {rel}")
    return p


# ----- list_dir --------------------------------------------------------------

class ListDirArgs(BaseModel):
    path: str = Field(".", description="Directory path relative to the workspace root.")
    pattern: str | None = Field(None, description='Glob filter against file name, e.g. "*.cpp". None = no filter.')
    recursive: bool = Field(False, description="Recurse into subdirectories.")
    max_depth: int = Field(3, ge=1, le=10, description="Max recursion depth (only used when recursive=true).")


class ListDirTool(Tool):
    name = "list_dir"
    description = (
        "List directory contents. Returns names (non-recursive) or workspace-relative paths "
        "(recursive). Directories are suffixed with '/'. Supports glob pattern and bounded recursion."
    )
    args_model = ListDirArgs

    async def run(self, args: ListDirArgs) -> list[str]:
        root = _resolve(args.path)
        if not root.is_dir():
            raise NotADirectoryError(args.path)
        results: list[str] = []
        if args.recursive:
            for p in root.rglob("*"):
                if len(p.relative_to(root).parts) > args.max_depth:
                    continue
                if args.pattern and not p.match(args.pattern):
                    continue
                rel = p.relative_to(root).as_posix() + ("/" if p.is_dir() else "")
                results.append(rel)
        else:
            for p in root.iterdir():
                if args.pattern and not p.match(args.pattern):
                    continue
                results.append(p.name + ("/" if p.is_dir() else ""))
        return sorted(results)


# ----- read_file -------------------------------------------------------------

class ReadFileArgs(BaseModel):
    path: str = Field(..., description="File path relative to workspace.")
    offset: int = Field(1, ge=1, description="1-indexed line number to start reading from.")
    limit: int | None = Field(None, ge=1, description="Max lines to return; None = read to EOF.")


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a text file. Output is line-numbered like `cat -n` (e.g. '   42\\tfoo();'). "
        "The 'N\\t' prefix is metadata — DO NOT include it when calling edit_file. "
        "Supports 'offset' (1-indexed start line) and 'limit' (max lines)."
    )
    args_model = ReadFileArgs

    async def run(self, args: ReadFileArgs) -> str:
        p = _resolve(args.path)
        lines = p.read_text().splitlines()
        start = args.offset - 1
        if start >= len(lines):
            return f"[offset {args.offset} is past EOF; file has {len(lines)} lines]"
        end = len(lines) if args.limit is None else min(start + args.limit, len(lines))
        width = max(4, len(str(end)))
        return "\n".join(f"{i+1:>{width}}\t{lines[i]}" for i in range(start, end))


# ----- write_file ------------------------------------------------------------

class WriteFileArgs(BaseModel):
    path: str = Field(..., description="File path relative to workspace.")
    content: str = Field(..., description="Full file content to write; overwrites if exists.")


class WriteFileTool(Tool):
    name = "write_file"
    description = "Create or fully overwrite a text file. Parent dirs are created as needed."
    args_model = WriteFileArgs

    async def run(self, args: WriteFileArgs) -> str:
        p = _resolve(args.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args.content)
        return f"wrote {len(args.content)} bytes to {args.path}"


# ----- edit_file (exact find-and-replace) -----------------------------------

class EditFileArgs(BaseModel):
    path: str = Field(..., description="File path relative to workspace.")
    old: str = Field(..., description="Exact substring to replace.")
    new: str = Field(..., description="Replacement substring.")
    replace_all: bool = Field(
        False,
        description="If true, replace every occurrence; otherwise `old` must be unique in the file.",
    )


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Find-and-replace inside a file. Default: `old` must occur exactly once "
        "(fails on 0 or >1 matches). Set replace_all=true to substitute every occurrence."
    )
    args_model = EditFileArgs

    async def run(self, args: EditFileArgs) -> str:
        p = _resolve(args.path)
        text = p.read_text()
        n = text.count(args.old)
        if n == 0:
            raise ValueError("`old` not found in file")
        if n > 1 and not args.replace_all:
            raise ValueError(
                f"`old` is not unique (appears {n} times); pass replace_all=true "
                f"or include more surrounding context"
            )
        new_text = text.replace(args.old, args.new) if args.replace_all else text.replace(args.old, args.new, 1)
        p.write_text(new_text)
        return f"edited {args.path} ({n} replacement{'s' if n > 1 else ''})"


# ----- compile_cpp -----------------------------------------------------------

class CompileCppArgs(BaseModel):
    sources: list[str] = Field(..., description="One or more C++ source files (relative to workspace).")
    output: str = Field(..., description="Output executable path (relative to workspace).")
    std: str = Field("c++17", description="-std= value, e.g. c++17, c++20.")
    optimization: str = Field("O0", description="Optimization level: O0, O1, O2, O3, Os.")
    extra_flags: list[str] = Field(
        default_factory=list,
        description="Additional g++ flags, e.g. ['-g', '-DDEBUG', '-Iinclude', '-pthread'].",
    )


class CompileCppTool(Tool):
    name = "compile_cpp"
    description = (
        "Compile one or more C++ source files with g++ -Wall -Wextra. "
        "Returns 'ok' or the compiler error log. Supports multi-file builds, "
        "custom optimization level, and extra flags."
    )
    args_model = CompileCppArgs

    async def run(self, args: CompileCppArgs) -> str:
        if not args.sources:
            raise ValueError("at least one source file is required")
        srcs = [str(_resolve(s)) for s in args.sources]
        out = _resolve(args.output)
        cmd = [
            "g++", f"-std={args.std}", f"-{args.optimization}",
            "-Wall", "-Wextra", *args.extra_flags, *srcs, "-o", str(out),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT)
        except subprocess.TimeoutExpired:
            return f"compile timeout after {COMPILE_TIMEOUT}s"
        if proc.returncode != 0:
            return f"compile failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        warn = proc.stderr.strip()
        return f"ok (warnings:\n{warn})" if warn else "ok"


# ----- run_exec --------------------------------------------------------------

class RunExecArgs(BaseModel):
    path: str = Field(..., description="Executable path (relative to workspace).")
    args: list[str] = Field(default_factory=list, description="Command-line arguments.")
    stdin: str = Field("", description="Text fed on stdin.")
    timeout: int = Field(
        RUN_TIMEOUT, ge=1, le=30,
        description=f"Timeout in seconds (1-30, default {RUN_TIMEOUT}).",
    )


class RunExecTool(Tool):
    name = "run_exec"
    description = (
        f"Run a workspace executable with a configurable timeout "
        f"(default {RUN_TIMEOUT}s, max 30s). Returns exit code, stdout, stderr."
    )
    args_model = RunExecArgs

    async def run(self, args: RunExecArgs) -> str:
        exe = _resolve(args.path)
        if not exe.is_file() or not os.access(exe, os.X_OK):
            raise FileNotFoundError(f"{args.path} is not an executable file")
        try:
            proc = subprocess.run(
                [str(exe), *args.args],
                input=args.stdin,
                capture_output=True, text=True,
                timeout=args.timeout,
                cwd=str(WORKSPACE),
            )
        except subprocess.TimeoutExpired:
            return f"run timeout after {args.timeout}s"
        return (
            f"exit={proc.returncode}\n"
            f"--stdout--\n{proc.stdout}"
            f"--stderr--\n{proc.stderr}"
        )


CODING_TOOLS = [
    ListDirTool(),
    ReadFileTool(),
    WriteFileTool(),
    EditFileTool(),
    CompileCppTool(),
    RunExecTool(),
]
