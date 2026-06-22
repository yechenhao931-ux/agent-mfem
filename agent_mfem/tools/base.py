"""Tool: a Runnable with a typed args model.

Subclass `Tool` and implement `run`, or wrap an async function via `@tool`.
`invoke` always returns a `ToolResult` so the agent loop can route errors
without exception handling at the call site.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel

from agent_mfem.core.runnable import Runnable


@dataclass
class ToolResult:
    name: str
    ok: bool
    value: Any = None
    error: str | None = None


class Tool(Runnable):
    name: str = ""
    description: str = ""
    args_model: type[BaseModel] | None = None

    async def run(self, args: BaseModel | dict | None) -> Any:
        raise NotImplementedError

    async def invoke(self, input: BaseModel | dict | None = None) -> ToolResult:
        try:
            args = self._coerce_args(input)
            value = await self.run(args)
            return ToolResult(name=self.name, ok=True, value=value)
        except Exception as e:
            return ToolResult(name=self.name, ok=False, error=repr(e))

    def _coerce_args(self, input: Any) -> BaseModel | dict | None:
        if self.args_model is None:
            return input
        if isinstance(input, self.args_model):
            return input
        if input is None:
            return self.args_model()
        if isinstance(input, dict):
            return self.args_model(**input)
        raise TypeError(f"cannot coerce {type(input).__name__} to {self.args_model.__name__}")


def tool(
    name: str,
    description: str = "",
    args_model: type[BaseModel] | None = None,
) -> Callable[[Callable[..., Awaitable[Any]]], Tool]:
    """Decorator: wrap an async function as a Tool instance."""

    def wrap(fn: Callable[..., Awaitable[Any]]) -> Tool:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"{fn.__name__} must be async")

        class _FnTool(Tool):
            pass

        _FnTool.name = name
        _FnTool.description = description
        _FnTool.args_model = args_model

        async def _run(self, args):
            if args_model is not None:
                return await fn(args)
            return await fn()

        _FnTool.run = _run
        return _FnTool()

    return wrap
