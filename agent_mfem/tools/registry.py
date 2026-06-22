"""Tool registry.

Tools self-register via `@register`. Useful for both lookup-by-name and
rendering to an OpenAI-compatible tool-call schema.
"""

from __future__ import annotations

from typing import Iterable

from agent_mfem.tools.base import Tool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> Tool:
        if not tool.name:
            raise ValueError("Tool.name must be set")
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def all(self) -> Iterable[Tool]:
        return self._tools.values()

    def openai_schema(self) -> list[dict]:
        out = []
        for t in self._tools.values():
            params = t.args_model.model_json_schema() if t.args_model else {"type": "object"}
            out.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": params,
                },
            })
        return out


default_registry = ToolRegistry()


def register(tool_or_cls):
    """Register a Tool instance or class. Returns the same object for chaining."""
    if isinstance(tool_or_cls, Tool):
        default_registry.add(tool_or_cls)
        return tool_or_cls
    if isinstance(tool_or_cls, type) and issubclass(tool_or_cls, Tool):
        default_registry.add(tool_or_cls())
        return tool_or_cls
    raise TypeError(f"register expects Tool or Tool subclass, got {type(tool_or_cls)}")
