"""Minimal Agent: ReActAgent driving two registered tools.

Run:
    OPENAI_API_KEY=sk-... python examples/agent_demo.py
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, Field

from agent_mfem.agent import ReActAgent
from agent_mfem.llm import LLMClient
from agent_mfem.tools import Tool, default_registry, register


# --- tool 1: arithmetic --------------------------------------------------------

class AddArgs(BaseModel):
    a: float = Field(..., description="left operand")
    b: float = Field(..., description="right operand")


@register
class AddTool(Tool):
    name = "add"
    description = "Return a + b."
    args_model = AddArgs

    async def run(self, args: AddArgs) -> float:
        return args.a + args.b


# --- tool 2: fake weather lookup -----------------------------------------------

class WeatherArgs(BaseModel):
    city: str = Field(..., description="city name")


@register
class WeatherTool(Tool):
    name = "get_weather"
    description = "Look up the current weather for a city. Returns a JSON object."
    args_model = WeatherArgs

    async def run(self, args: WeatherArgs) -> dict:
        # Stub: replace with a real API call.
        table = {
            "shanghai": {"temp_c": 28, "condition": "humid"},
            "beijing": {"temp_c": 22, "condition": "clear"},
        }
        info = table.get(args.city.lower(), {"temp_c": 20, "condition": "unknown"})
        return {"city": args.city, **info}


# --- agent ---------------------------------------------------------------------

async def main() -> None:
    llm = LLMClient(model="gpt-4o-mini")
    tools = list(default_registry.all())

    agent = ReActAgent(
        llm,
        tools,
        system_prompt=(
            "You answer the user's question by calling tools when useful. "
            "If you can answer from tool results directly, do so concisely."
        ),
        max_iters=5,
    )
    result = await agent.run(
        "What is 12 + 7, and how warm is it in Shanghai right now?"
    )
    print("answer:", result.answer)
    print("iterations:", result.trace.iterations, "| tool calls:", result.trace.tool_calls)


if __name__ == "__main__":
    asyncio.run(main())
