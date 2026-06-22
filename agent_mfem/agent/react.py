"""Minimal ReAct-style agent using native tool calling.

Loop:
    history = [system, user(question)]
    repeat up to max_iters:
        ai = await llm.invoke(history)
        history.append(ai)
        if not ai.tool_calls:
            return ai.content
        for tc in ai.tool_calls:
            result = await tools[tc.name].invoke(tc.arguments)
            history.append(tool_response(...))

The agent does NOT mandate a prompt format — the model's native
tool-calling protocol does the routing. Swap in a custom system prompt
to bias behavior; swap in a different LLM/tool set freely.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agent_mfem.llm.client import LLMClient
from agent_mfem.llm.messages import Message, system, tool_response, user
from agent_mfem.tools.base import Tool

if TYPE_CHECKING:
    from agent_mfem.observability import RunLogger


@dataclass
class AgentTrace:
    iterations: int = 0
    tool_calls: int = 0
    messages: list[Message] = field(default_factory=list)


@dataclass
class AgentResult:
    answer: str
    trace: AgentTrace


class ReActAgent:
    def __init__(
        self,
        llm: LLMClient,
        tools: list[Tool],
        *,
        system_prompt: str = "You are a helpful assistant. Use tools when useful.",
        max_iters: int = 10,
        logger: "RunLogger | None" = None,
    ):
        self.llm = llm.bind_tools(tools)
        if logger is not None:
            self.llm.logger = logger
        self.tools_by_name = {t.name: t for t in tools}
        self.system_prompt = system_prompt
        self.max_iters = max_iters
        self.logger = logger

    async def run(self, question: str) -> AgentResult:
        trace = AgentTrace()
        history: list[Message] = [system(self.system_prompt), user(question)]

        for _ in range(self.max_iters):
            trace.iterations += 1
            ai_msg = await self.llm.invoke(history)
            history.append(ai_msg)

            if not ai_msg.tool_calls:
                trace.messages = history
                return AgentResult(answer=ai_msg.content, trace=trace)

            for tc in ai_msg.tool_calls:
                trace.tool_calls += 1
                if self.logger:
                    self.logger.log_tool_call(tc.name, tc.arguments)
                tool = self.tools_by_name.get(tc.name)
                if tool is None:
                    err = f"unknown tool: {tc.name}"
                    if self.logger:
                        self.logger.log_tool_result(tc.name, ok=False, error=err)
                    history.append(tool_response(
                        json.dumps({"error": err}),
                        tool_call_id=tc.id,
                        name=tc.name,
                    ))
                    continue
                result = await tool.invoke(tc.arguments)
                if self.logger:
                    self.logger.log_tool_result(
                        tc.name, ok=result.ok,
                        value=result.value if result.ok else None,
                        error=result.error if not result.ok else None,
                    )
                history.append(tool_response(
                    _serialize(result.value if result.ok else {"error": result.error}),
                    tool_call_id=tc.id,
                    name=tc.name,
                ))

        trace.messages = history
        return AgentResult(answer="[max iterations reached]", trace=trace)


def _serialize(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)
