"""Coding Agent demo: LLM-driven agent with real file IO + g++ + run tools.

All file paths are sandboxed to ./workspace (override via AGENT_WORKSPACE).

Run:
    set -a; source .env.example; set +a
    python3 coding_agent_demo.py
"""

from __future__ import annotations

import asyncio

from agent_mfem.agent import ReActAgent
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.tools.coding import CODING_TOOLS, WORKSPACE


async def main() -> None:
    llm = LLMClient()
    task = (
        "在工作目录创建 sum.cpp:程序从命令行参数 argv[1] 读取正整数 N,"
        "输出 1 到 N 的累加和(一行一个数字)。"
        "编译为可执行文件 sum,然后运行你自定义参数正整数x，运行./sum x，确认时候最后输出为x"
    )

    print(f"workspace: {WORKSPACE}")
    with RunLogger() as log:
        agent = ReActAgent(
            llm, CODING_TOOLS,
            system_prompt=(
                "你是 C++ 编码助理。你能调用以下工具:\n"
                "  list_dir / read_file / write_file / edit_file / compile_cpp / run_exec\n"
                "所有路径都是相对工作目录的相对路径,禁止使用绝对路径或 ..。\n"
                "标准流程:write_file 写源码 → compile_cpp 编译 → 若失败用 edit_file 修复后再编译 → "
                "run_exec 运行可执行文件并核对输出。\n"
                "完成后用一句话总结实际做了什么、最终结果是什么。"
            ),
            max_iters=12,
            logger=log,
        )
        result = await agent.run(task)
        print(f"\n=== answer ===\n{result.answer}")
        print(f"\n=== run summary ===")
        for k, v in log.summary().items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
