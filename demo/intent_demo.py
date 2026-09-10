"""NL → DSL 交互 demo: 自然语言需求 → 校验过的稳态热 DSL → MFEM C++。

缺少必要物理量时,Agent 会在终端追问你,补全后继续。

Run:
    python demo/intent_demo.py
    python demo/intent_demo.py "二维 0.1m 见方钢板,左侧 200℃,右侧对流散热 h=50 到 25℃,其余绝热"
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.agent import console_ask, parse_intent
from agent_mfem.agent.console_input import read_line
from agent_mfem.dsl import build_mesh, render
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    import os

    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _setup_logging() -> None:
    """流程级日志输出到控制台 (INFO)。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # 静音 openai/httpx 的请求行噪音


async def main() -> None:
    _load_env()
    _setup_logging()
    intent = " ".join(sys.argv[1:]) or read_line("描述你的热仿真需求> ").strip()

    # RunLogger 捕获完整 LLM 往返 (JSONL + 人类可读 .log) 到 logs/。
    base = ROOT / "logs" / f"intent_{time.strftime('%Y%m%d_%H%M%S')}"
    with RunLogger(path=base) as runlog:
        llm = LLMClient(logger=runlog)
        result = await parse_intent(llm, intent, ask_user=console_ask)

    print(f"\n=== 解析完成 (用了 {result.rounds} 轮) ===")
    if result.assumptions:
        print("默认假设:")
        for a in result.assumptions:
            print("  ·", a)

    print("\n=== 归一化 DSL ===")
    print(json.dumps(result.dsl.normalized(), indent=2, ensure_ascii=False))

    out = ROOT / "workspace" / "dsl_out" / "from_intent.cpp"
    out.parent.mkdir(parents=True, exist_ok=True)

    # 把归一化 DSL 也落盘 (cpp 同目录),便于复跑/审阅/复现。
    dsl_json = out.with_suffix(".json")
    dsl_json.write_text(json.dumps(result.dsl.normalized(), indent=2, ensure_ascii=False))
    print(f"\n已保存归一化 DSL → {dsl_json.relative_to(ROOT)}")

    out.write_text(render(result.dsl).code)
    print(f"已渲染 MFEM C++ → {out.relative_to(ROOT)}")

    # gmsh 后端: 把 .geo + .msh 也生成到 cpp 同目录 (运行时 cpp 按相对路径加载 .msh)。
    if result.dsl.domain.mesh.backend == "gmsh":
        msh = build_mesh(result.dsl, out.parent)
        print(f"已生成 gmsh 网格 → {msh.relative_to(ROOT)} (+ 同目录 .geo)")

    print(f"LLM 往返日志 → {runlog.log_path.relative_to(ROOT)} (含 .jsonl)")
    usage = runlog.usage_summary()
    total = usage["total_tokens"] if usage["total_tokens"] is not None else "N/A"
    coverage = "完整" if usage["usage_complete"] else "不完整，部分请求未返回 usage"
    print(f"Token 用量（API usage）: {total}（{coverage}）")


if __name__ == "__main__":
    asyncio.run(main())
