"""Wrap a ReActAgent as a Tool so a parent agent can delegate via LLM tool calls.

The parent agent's LLM decides when to invoke a sub-agent by emitting a
tool-call against `SubAgentTool`. The sub-agent then runs its own ReAct
loop and returns its final answer string. The last `AgentResult` is kept
on the tool instance for post-hoc inspection (useful for measurements).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent_mfem.agent.react import AgentResult, ReActAgent
from agent_mfem.tools.base import Tool


class SubAgentArgs(BaseModel):
    task: str = Field(..., description="Natural-language task to delegate to the sub-agent.")


class SubAgentTool(Tool):
    args_model = SubAgentArgs

    def __init__(self, name: str, description: str, agent: ReActAgent):
        self.name = name
        self.description = description
        self.agent = agent
        self.last_result: AgentResult | None = None

    async def run(self, args: SubAgentArgs) -> str:
        result = await self.agent.run(args.task)
        self.last_result = result
        return result.answer
