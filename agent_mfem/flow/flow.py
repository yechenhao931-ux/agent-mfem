"""Flow: directed graph of nodes with optional conditional edges.

Usage:

    flow = Flow()
    flow.add(node_a)
    flow.add(node_b)
    flow.add(node_c)
    flow.set_entry("a")
    flow.add_edge("a", "b")                              # unconditional
    flow.add_edge("b", "c", lambda s: s["ok"])           # conditional
    flow.add_edge("b", END, lambda s: not s["ok"])
    final_state = await flow.run({"input": "..."})

Edge selection: for each node, edges are checked in declaration order;
the first whose condition is True (or unconditional) fires.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from agent_mfem.flow.node import Node


END = "__END__"

EdgeCondition = Callable[[dict[str, Any]], bool]


@dataclass
class Edge:
    src: str
    dst: str
    condition: EdgeCondition | None = None


@dataclass
class Flow:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    entry: str | None = None
    max_steps: int = 100

    def add(self, node: Node) -> "Flow":
        if not node.name:
            raise ValueError("Node.name must be set")
        if node.name in self.nodes:
            raise ValueError(f"duplicate node: {node.name}")
        self.nodes[node.name] = node
        return self

    def add_edge(self, src: str, dst: str, condition: EdgeCondition | None = None) -> "Flow":
        self.edges.append(Edge(src=src, dst=dst, condition=condition))
        return self

    def set_entry(self, name: str) -> "Flow":
        self.entry = name
        return self

    def _next(self, current: str, state: dict[str, Any]) -> str | None:
        for e in self.edges:
            if e.src != current:
                continue
            if e.condition is None or e.condition(state):
                return e.dst
        return None

    async def run(self, state: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.entry is None:
            raise RuntimeError("entry node not set")
        state = dict(state or {})
        current = self.entry
        for _ in range(self.max_steps):
            if current == END:
                return state
            node = self.nodes.get(current)
            if node is None:
                raise KeyError(f"unknown node: {current}")
            state = await node.run(state)
            nxt = self._next(current, state)
            if nxt is None:
                return state
            current = nxt
        raise RuntimeError(f"flow exceeded max_steps={self.max_steps}")
