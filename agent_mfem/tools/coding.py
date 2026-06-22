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
RUN_TIMEOUT = 5
COMPILE_TIMEOUT = 15


def _resolve(rel: str) -> Path:
    p = (WORKSPACE / rel).resolve()
    if p != WORKSPACE and WORKSPACE not in p.parents:
        raise ValueError(f"path escapes workspace: {rel}")
    return p


# ----- list_dir --------------------------------------------------------------

class ListDirArgs(BaseModel):
    path: str = Field(".", description="Directory path relative to the workspace root.")


class ListDirTool(Tool):
    name = "list_dir"
    description = "List names inside a directory (relative to workspace)."
    args_model = ListDirArgs

    async def run(self, args: ListDirArgs) -> list[str]:
        p = _resolve(args.path)
        if not p.is_dir():
            raise NotADirectoryError(args.path)
        return sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())


# ----- read_file -------------------------------------------------------------

class ReadFileArgs(BaseModel):
    path: str = Field(..., description="File path relative to workspace.")


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read a text file's full contents."
    args_model = ReadFileArgs

    async def run(self, args: ReadFileArgs) -> str:
        return _resolve(args.path).read_text()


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
    old: str = Field(..., description="Exact substring to replace. Must occur exactly once.")
    new: str = Field(..., description="Replacement substring.")


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Replace one exact occurrence of `old` with `new` in a file. "
        "Fails if `old` is missing or appears more than once."
    )
    args_model = EditFileArgs

    async def run(self, args: EditFileArgs) -> str:
        p = _resolve(args.path)
        text = p.read_text()
        n = text.count(args.old)
        if n == 0:
            raise ValueError("`old` not found in file")
        if n > 1:
            raise ValueError(f"`old` is not unique (appears {n} times); add more context")
        p.write_text(text.replace(args.old, args.new, 1))
        return f"edited {args.path}"


# ----- compile_cpp -----------------------------------------------------------

class CompileCppArgs(BaseModel):
    source: str = Field(..., description="C++ source file (relative to workspace).")
    output: str = Field(..., description="Output executable path (relative to workspace).")
    std: str = Field("c++17", description="-std= value, e.g. c++17, c++20.")


class CompileCppTool(Tool):
    name = "compile_cpp"
    description = "Compile a C++ source file with g++ -Wall -Wextra. Returns 'ok' or the compiler error log."
    args_model = CompileCppArgs

    async def run(self, args: CompileCppArgs) -> str:
        src = _resolve(args.source)
        out = _resolve(args.output)
        try:
            proc = subprocess.run(
                ["g++", f"-std={args.std}", "-Wall", "-Wextra",
                 str(src), "-o", str(out)],
                capture_output=True, text=True, timeout=COMPILE_TIMEOUT,
            )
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


class RunExecTool(Tool):
    name = "run_exec"
    description = (
        f"Run a workspace executable with a {RUN_TIMEOUT}s timeout. "
        "Returns exit code, stdout, stderr."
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
                timeout=RUN_TIMEOUT,
                cwd=str(WORKSPACE),
            )
        except subprocess.TimeoutExpired:
            return f"run timeout after {RUN_TIMEOUT}s"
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
