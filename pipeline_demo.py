"""Multi-agent pipeline (C/C++): 需求分析 → 代码编写 → g++ 编译(失败回灌错误重写)。

Flow 是主流程,节点内显式调用各专职 Agent。
编译用 g++ -c -std=c++17 -Wall(只编不链,因此不需要 main)。
编译失败时通过条件边回到 code 节点,把错误信息塞回 coder 的输入。

Run:
    set -a; source .env.example; set +a
    python3 pipeline_demo.py
"""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
from pathlib import Path

from agent_mfem.agent import ReActAgent
from agent_mfem.flow import END, Flow, FnNode
from agent_mfem.llm import LLMClient

MAX_CODE_ATTEMPTS = 3
CXX = "g++"
CXX_FLAGS = ["-c", "-std=c++17", "-Wall", "-Wextra"]


def build_analyst(llm: LLMClient) -> ReActAgent:
    return ReActAgent(
        llm, [],
        system_prompt=(
            "你是需求分析师。输入是用户的自然语言需求,输出是给 C++ 程序员的简洁规格:\n"
            "- 函数签名(名字 + 参数 + 类型,使用 STL 类型如 std::vector<int>)\n"
            "- 返回值(类型 + 含义)\n"
            "- 关键边界情况(空容器/溢出等)\n"
            "用中文,不要输出代码。"
        ),
        max_iters=2,
    )


def build_coder(llm: LLMClient) -> ReActAgent:
    return ReActAgent(
        llm, [],
        system_prompt=(
            "你是 C++ 程序员。根据规格写一个独立的 C++ 函数(C++17)。\n"
            "硬性要求:\n"
            "- 只输出代码,用 ```cpp ...``` 三引号代码块包裹\n"
            "- 必须包含函数所需的全部 #include(如 <vector>、<cstdint>)\n"
            "- 不要写 main、不要写测试、不要解释\n"
            "- 代码必须能通过 `g++ -c -std=c++17 -Wall -Wextra` 编译(0 warning 0 error)"
        ),
        max_iters=2,
    )


def extract_code(text: str) -> str:
    s = text.strip()
    if "```" not in s:
        return s
    s = s.split("```", 2)[1]
    for tag in ("cpp", "c++", "c"):
        if s.lower().startswith(tag):
            s = s[len(tag):]
            break
    return s.rsplit("```", 1)[0].strip()


async def main() -> None:
    llm = LLMClient()
    analyst = build_analyst(llm)
    coder = build_coder(llm)

    async def analyze(state: dict) -> dict:
        result = await analyst.run(state["requirement"])
        state["spec"] = result.answer
        return state

    async def code(state: dict) -> dict:
        task = f"规格说明:\n{state['spec']}"
        if state.get("compile_log"):
            task += (
                f"\n\n上一次提交的代码:\n```python\n{state['code']}\n```"
                f"\n编译错误:\n{state['compile_log']}\n请修正并重新输出完整函数。"
            )
        result = await coder.run(task)
        state["code"] = extract_code(result.answer)
        state["attempts"] = state.get("attempts", 0) + 1
        return state

    async def compile_step(state: dict) -> dict:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "gen.cpp"
            obj = Path(d) / "gen.o"
            src.write_text(state["code"])
            proc = subprocess.run(
                [CXX, *CXX_FLAGS, str(src), "-o", str(obj)],
                capture_output=True, text=True,
            )
            if proc.returncode == 0 and not proc.stderr.strip():
                state["compile_ok"] = True
                state["compile_log"] = ""
            else:
                state["compile_ok"] = False
                state["compile_log"] = (proc.stderr or proc.stdout).strip()
        return state

    flow = (
        Flow()
        .add(FnNode("analyze", analyze))
        .add(FnNode("code", code))
        .add(FnNode("compile", compile_step))
        .set_entry("analyze")
    )
    flow.add_edge("analyze", "code")
    flow.add_edge("code", "compile")
    flow.add_edge(
        "compile", "code",
        lambda s: not s["compile_ok"] and s["attempts"] < MAX_CODE_ATTEMPTS,
    )
    flow.add_edge("compile", END)

    final = await flow.run({
        "requirement": (
            "先写一个无法编译通过的的c++文件，我看看Agent会不会自动修复"
        ),
    })

    print("=== 规格 ===")
    print(final["spec"])
    print("\n=== 代码 ===")
    print(final["code"])
    print(f"\n=== 编译: ok={final['compile_ok']} | attempts={final['attempts']} ===")
    if not final["compile_ok"]:
        print(final["compile_log"])


if __name__ == "__main__":
    asyncio.run(main())
