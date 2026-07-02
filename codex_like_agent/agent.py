"""Codex-like self-loop agent built on the project LLM/logging primitives."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agent_mfem.llm import LLMClient, Message, system, tool_response, user
from agent_mfem.tools import Tool

if TYPE_CHECKING:
    from agent_mfem.observability import RunLogger


DEFAULT_SYSTEM_PROMPT = """你是一个类似 Codex 的自循环编码 Agent,运行在本地代码仓库中。

你可以通过工具读取文件、搜索文本、创建/编辑文件、运行 Bash 命令,也可能通过 MCP 获得同名工具。

工作原则:
- 先理解用户目标和仓库结构,必要时读取相关文件。
- 改文件前先确认现状;小改动优先用 replace_in_file,新文件或整文件生成用 write_file。
- 运行命令时使用最小必要命令,关注退出码、stdout、stderr。
- 遇到报错时读取错误信息,修复后继续验证。
- 完成前尽量运行与改动相关的检查、示例或导入测试。
- 工具结果才是事实来源;不要编造文件内容、命令输出或测试结果。
- 最终回答用简短中文说明做了什么、改了哪些关键文件、验证结果如何。

路径规则:
- 默认所有路径都相对 workspace 根目录。
- 不要使用绝对路径或 `..` 逃出 workspace。
"""


@dataclass
class AgentTrace:
    iterations: int = 0
    tool_calls: int = 0
    max_iters_reached: bool = False
    messages: list[Message] = field(default_factory=list)


@dataclass
class AgentResult:
    answer: str
    trace: AgentTrace


class CodexLikeAgent:
    """A native tool-calling loop with Codex-style coding instructions."""

    def __init__(
        self,
        llm: LLMClient,
        tools: list[Tool],
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iters: int = 30,
        logger: "RunLogger | None" = None,
    ) -> None:
        self.llm = llm.bind_tools(tools)
        if logger is not None:
            self.llm.logger = logger
        self.tools_by_name = {tool.name: tool for tool in tools}
        self.system_prompt = system_prompt
        self.max_iters = max_iters
        self.logger = logger

    async def run(self, task: str) -> AgentResult:
        trace = AgentTrace()
        history: list[Message] = [system(self.system_prompt), user(task)]

        for _ in range(self.max_iters):
            trace.iterations += 1
            ai_msg = await self.llm.invoke(history)
            history.append(ai_msg)

            if not ai_msg.tool_calls:
                trace.messages = history
                return AgentResult(answer=ai_msg.content, trace=trace)

            for tc in ai_msg.tool_calls:
                trace.tool_calls += 1
                if self.logger is not None:
                    self.logger.log_tool_call(tc.name, tc.arguments)

                tool = self.tools_by_name.get(tc.name)
                if tool is None:
                    err = f"unknown tool: {tc.name}"
                    if self.logger is not None:
                        self.logger.log_tool_result(tc.name, ok=False, error=err)
                    history.append(
                        tool_response(
                            _serialize({"error": err}),
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )
                    continue

                result = await tool.invoke(tc.arguments)
                if self.logger is not None:
                    self.logger.log_tool_result(
                        tc.name,
                        ok=result.ok,
                        value=result.value if result.ok else None,
                        error=result.error if not result.ok else None,
                    )
                history.append(
                    tool_response(
                        _serialize(result.value if result.ok else {"error": result.error}),
                        tool_call_id=tc.id,
                        name=tc.name,
                    )
                )

        trace.max_iters_reached = True
        trace.messages = history
        return AgentResult(answer="[max iterations reached]", trace=trace)


def _serialize(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)
