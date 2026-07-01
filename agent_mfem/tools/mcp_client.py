"""Adapters that let ReActAgent consume tools from an MCP server."""

from __future__ import annotations

import sys
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Any, TextIO

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, ContentBlock

from agent_mfem.tools.base import Tool


class MCPTool(Tool):
    """A remote MCP tool presented through the local Tool interface."""

    args_model = None

    def __init__(
        self,
        session: ClientSession,
        *,
        name: str,
        description: str,
        input_schema: dict[str, Any],
    ) -> None:
        self._session = session
        self.name = name
        self.description = description
        self.input_schema = input_schema

    async def run(self, args: dict | None) -> Any:
        result = await self._session.call_tool(self.name, args or {})
        if result.isError:
            raise RuntimeError(_tool_result_text(result) or f"MCP tool {self.name} failed")
        if result.structuredContent is not None:
            structured = result.structuredContent
            if isinstance(structured, dict) and set(structured) == {"result"}:
                return structured["result"]
            return structured
        return _tool_result_text(result)


class MCPStdioToolClient:
    """Owns a stdio MCP process and exposes its tools as local Tool objects."""

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        errlog: TextIO = sys.stderr,
    ) -> None:
        self.server = StdioServerParameters(
            command=command,
            args=args or [],
            cwd=cwd,
            env=env,
        )
        self.errlog = errlog
        self.tools: list[Tool] = []
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> "MCPStdioToolClient":
        self._stack = AsyncExitStack()
        read_stream, write_stream = await self._stack.enter_async_context(
            stdio_client(self.server, errlog=self.errlog)
        )
        self._session = await self._stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self._session.initialize()
        await self.refresh_tools()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._stack is not None:
            await self._stack.__aexit__(exc_type, exc, tb)

    async def refresh_tools(self) -> list[Tool]:
        if self._session is None:
            raise RuntimeError("MCP client is not connected")
        listed = await self._session.list_tools()
        self.tools = [
            MCPTool(
                self._session,
                name=tool.name,
                description=tool.description or "",
                input_schema=tool.inputSchema,
            )
            for tool in listed.tools
        ]
        return self.tools


def _tool_result_text(result: CallToolResult) -> str:
    return _content_blocks_text(result.content)


def _content_blocks_text(blocks: list[ContentBlock]) -> str:
    texts: list[str] = []
    other: list[dict[str, Any]] = []
    for block in blocks:
        if getattr(block, "type", None) == "text":
            texts.append(getattr(block, "text", ""))
        elif hasattr(block, "model_dump"):
            other.append(block.model_dump(mode="json", by_alias=True, exclude_none=True))
        else:
            other.append({"type": type(block).__name__, "value": str(block)})
    if other:
        return str({"text": "\n".join(texts), "content": other})
    return "\n".join(texts)
