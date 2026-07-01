"""MCP server exposing the existing agent-mfem coding tools.

Run directly for stdio transport:
    python -m agent_mfem.mcp_server
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from agent_mfem.tools.base import Tool
from agent_mfem.tools.coding import (
    CompileCppArgs,
    CompileCppTool,
    EditFileArgs,
    EditFileTool,
    ListDirArgs,
    ListDirTool,
    ReadFileArgs,
    ReadFileTool,
    RunExecArgs,
    RunExecTool,
    WriteFileArgs,
    WriteFileTool,
)

mcp = FastMCP(
    "agent-mfem",
    instructions=(
        "Coding tools for the agent-mfem workspace. All paths are relative to "
        "AGENT_WORKSPACE and must not use absolute paths or '..'."
    ),
)

_LIST_DIR = ListDirTool()
_READ_FILE = ReadFileTool()
_WRITE_FILE = WriteFileTool()
_EDIT_FILE = EditFileTool()
_COMPILE_CPP = CompileCppTool()
_RUN_EXEC = RunExecTool()


async def _invoke(tool: Tool, args: Any) -> Any:
    result = await tool.invoke(args)
    if not result.ok:
        raise ToolError(result.error or f"{tool.name} failed")
    return result.value


@mcp.tool(name=_LIST_DIR.name, description=_LIST_DIR.description)
async def list_dir(
    path: str = ".",
    pattern: str | None = None,
    recursive: bool = False,
    max_depth: int = 3,
) -> list[str]:
    return await _invoke(
        _LIST_DIR,
        ListDirArgs(path=path, pattern=pattern, recursive=recursive, max_depth=max_depth),
    )


@mcp.tool(name=_READ_FILE.name, description=_READ_FILE.description)
async def read_file(path: str, offset: int = 1, limit: int | None = None) -> str:
    return await _invoke(_READ_FILE, ReadFileArgs(path=path, offset=offset, limit=limit))


@mcp.tool(name=_WRITE_FILE.name, description=_WRITE_FILE.description)
async def write_file(path: str, content: str) -> str:
    return await _invoke(_WRITE_FILE, WriteFileArgs(path=path, content=content))


@mcp.tool(name=_EDIT_FILE.name, description=_EDIT_FILE.description)
async def edit_file(path: str, old: str, new: str, replace_all: bool = False) -> str:
    return await _invoke(
        _EDIT_FILE,
        EditFileArgs(path=path, old=old, new=new, replace_all=replace_all),
    )


@mcp.tool(name=_COMPILE_CPP.name, description=_COMPILE_CPP.description)
async def compile_cpp(
    sources: list[str],
    output: str,
    std: str = "c++17",
    optimization: str = "O0",
    extra_flags: list[str] | None = None,
) -> str:
    return await _invoke(
        _COMPILE_CPP,
        CompileCppArgs(
            sources=sources,
            output=output,
            std=std,
            optimization=optimization,
            extra_flags=extra_flags or [],
        ),
    )


@mcp.tool(name=_RUN_EXEC.name, description=_RUN_EXEC.description)
async def run_exec(
    path: str,
    args: list[str] | None = None,
    stdin: str = "",
    timeout: int = 30,
) -> str:
    return await _invoke(
        _RUN_EXEC,
        RunExecArgs(path=path, args=args or [], stdin=stdin, timeout=timeout),
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
