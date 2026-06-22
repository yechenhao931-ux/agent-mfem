"""Node primitive.

A node is a named async unit that reads and returns a state dict.
Compose nodes into a Flow via `flow.flow.Flow`.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable


class Node:
    name: str = ""

    async def run(self, state: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class FnNode(Node):
    """Wrap a plain async function as a Node."""

    def __init__(self, name: str, fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]):
        self.name = name
        self._fn = fn

    async def run(self, state: dict[str, Any]) -> dict[str, Any]:
        return await self._fn(state)
