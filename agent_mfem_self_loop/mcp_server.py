"""MCP stdio server exposing Agent-MFEM Self-Loop local tools.

Run:
    python3 -m agent_mfem_self_loop.mcp_server
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from agent_mfem.tools import Tool
from agent_mfem_self_loop.tools import (
    AppendFileArgs,
    AppendFileTool,
    BashArgs,
    BashTool,
    FindFilesArgs,
    FindFilesTool,
    ListDirArgs,
    ListDirTool,
    ReadFileArgs,
    ReadFileTool,
    ReplaceInFileArgs,
    ReplaceInFileTool,
    SearchTextArgs,
    SearchTextTool,
    WriteFileArgs,
    WriteFileTool,
)

mcp = FastMCP(
    "agent-mfem-self-loop",
    instructions=(
        "Agent-MFEM Self-Loop coding tools. Paths are resolved relative to "
        "AGENT_MFEM_SELF_LOOP_WORKSPACE "
        "and must stay inside that workspace."
    ),
)

_BASH = BashTool()
_LIST_DIR = ListDirTool()
_FIND_FILES = FindFilesTool()
_SEARCH_TEXT = SearchTextTool()
_READ_FILE = ReadFileTool()
_WRITE_FILE = WriteFileTool()
_APPEND_FILE = AppendFileTool()
_REPLACE_IN_FILE = ReplaceInFileTool()


async def _invoke(tool: Tool, args: Any) -> Any:
    result = await tool.invoke(args)
    if not result.ok:
        raise ToolError(result.error or f"{tool.name} failed")
    return result.value


@mcp.tool(name=_BASH.name, description=_BASH.description)
async def bash(
    command: str,
    cwd: str = ".",
    timeout: int = 30,
    max_output_chars: int = 12000,
) -> dict[str, Any]:
    return await _invoke(
        _BASH,
        BashArgs(
            command=command,
            cwd=cwd,
            timeout=timeout,
            max_output_chars=max_output_chars,
        ),
    )


@mcp.tool(name=_LIST_DIR.name, description=_LIST_DIR.description)
async def list_dir(
    path: str = ".",
    pattern: str | None = None,
    recursive: bool = False,
    max_depth: int = 3,
    include_hidden: bool = False,
    max_entries: int = 200,
) -> dict[str, Any]:
    return await _invoke(
        _LIST_DIR,
        ListDirArgs(
            path=path,
            pattern=pattern,
            recursive=recursive,
            max_depth=max_depth,
            include_hidden=include_hidden,
            max_entries=max_entries,
        ),
    )


@mcp.tool(name=_FIND_FILES.name, description=_FIND_FILES.description)
async def find_files(
    pattern: str,
    path: str = ".",
    include_hidden: bool = False,
    max_results: int = 200,
) -> dict[str, Any]:
    return await _invoke(
        _FIND_FILES,
        FindFilesArgs(
            pattern=pattern,
            path=path,
            include_hidden=include_hidden,
            max_results=max_results,
        ),
    )


@mcp.tool(name=_SEARCH_TEXT.name, description=_SEARCH_TEXT.description)
async def search_text(
    pattern: str,
    path: str = ".",
    glob: str | None = None,
    regex: bool = True,
    case_sensitive: bool = True,
    max_results: int = 80,
    max_output_chars: int = 12000,
) -> dict[str, Any]:
    return await _invoke(
        _SEARCH_TEXT,
        SearchTextArgs(
            pattern=pattern,
            path=path,
            glob=glob,
            regex=regex,
            case_sensitive=case_sensitive,
            max_results=max_results,
            max_output_chars=max_output_chars,
        ),
    )


@mcp.tool(name=_READ_FILE.name, description=_READ_FILE.description)
async def read_file(
    path: str,
    offset: int = 1,
    limit: int | None = None,
    max_chars: int = 20000,
) -> dict[str, Any]:
    return await _invoke(
        _READ_FILE,
        ReadFileArgs(path=path, offset=offset, limit=limit, max_chars=max_chars),
    )


@mcp.tool(name=_WRITE_FILE.name, description=_WRITE_FILE.description)
async def write_file(
    path: str,
    content: str,
    overwrite: bool = True,
) -> dict[str, Any]:
    return await _invoke(
        _WRITE_FILE,
        WriteFileArgs(path=path, content=content, overwrite=overwrite),
    )


@mcp.tool(name=_APPEND_FILE.name, description=_APPEND_FILE.description)
async def append_file(
    path: str,
    content: str,
    create: bool = True,
) -> dict[str, Any]:
    return await _invoke(
        _APPEND_FILE,
        AppendFileArgs(path=path, content=content, create=create),
    )


@mcp.tool(name=_REPLACE_IN_FILE.name, description=_REPLACE_IN_FILE.description)
async def replace_in_file(
    path: str,
    old: str,
    new: str,
    replace_all: bool = False,
) -> dict[str, Any]:
    return await _invoke(
        _REPLACE_IN_FILE,
        ReplaceInFileArgs(path=path, old=old, new=new, replace_all=replace_all),
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
