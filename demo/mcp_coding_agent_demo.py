"""Run the existing ReActAgent with tools loaded from the local MCP server.

Run:
    set -a; source .env; set +a
    ./venv/bin/python mcp_coding_agent_demo.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.agent import ReActAgent
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.tools.coding import WORKSPACE
from agent_mfem.tools.mcp_client import MCPStdioToolClient


async def main() -> None:

    task = (
        "在工作目录创建 sum.cpp:程序从命令行参数 argv[1] 读取正整数 N,"
        "输出 1 到 N 的累加和(一行一个数字)。"
        "编译为可执行文件 sum,然后运行你自定义参数正整数x，运行./sum x，确认时候最后输出为x"
    )

    env = {"AGENT_WORKSPACE": str(WORKSPACE)}
    print(f"workspace: {WORKSPACE}")

    async with MCPStdioToolClient(
        sys.executable,
        ["-m", "agent_mfem.mcp_server"],
        cwd=os.getcwd(),
        env=env,
    ) as mcp_tools:
        print("mcp tools:", ", ".join(t.name for t in mcp_tools.tools))
        with RunLogger() as log:
            agent = ReActAgent(
                LLMClient(),
                mcp_tools.tools,
                system_prompt=(
                    "你是 C++ 编码助理。你能调用 MCP 工具:\n"
                    "  list_dir / read_file / write_file / edit_file / compile_cpp / run_exec\n"
                    "所有路径都是相对工作目录的相对路径,禁止使用绝对路径或 ..。\n"
                    "标准流程:write_file 写源码 -> compile_cpp 编译 -> 若失败用 edit_file 修复后再编译 -> "
                    "run_exec 运行可执行文件并核对输出。\n"
                    "完成后用一句话总结实际做了什么、最终结果是什么。"
                ),
                max_iters=12,
                logger=log,
            )
            result = await agent.run(task)
            print(f"\n=== answer ===\n{result.answer}")
            print("\n=== run summary ===")
            for k, v in log.summary().items():
                print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
