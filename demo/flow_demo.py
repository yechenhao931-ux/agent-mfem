"""闭环 Flow demo: DSL → (RUN → DIAGNOSE → REPAIR → CONFIRM)* → DONE/HALT。

跑一份 DSL,失败时由 Agent 诊断 + 提修复,终端让你确认,通过后重跑,直到收敛或触发 HALT。

Run:
    # 自然语言需求: NL → DSL → 闭环 (全链)
    python demo/flow_demo.py "二维 0.1m 见方钢板,左 200℃ 右 0℃,其余绝热"
    # 消融:关闭运行前 SANITY_CHECK
    python demo/flow_demo.py --no-sanity "二维 0.1m 见方钢板,左 200℃ 右 0℃,其余绝热"
    # 给一份现成 DSL: 直接进闭环
    python demo/flow_demo.py examples/steady_heat_multimat_2d.json
    # 不给参数: 用 steady_heat_2d 注入 max_iter=2 演示「不收敛→自愈」
    python demo/flow_demo.py

需要 .env 里的 ECNU 凭据(PARSE/REPAIR 节点调 LLM);需要本机 MFEM(RUN 节点编译运行)。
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

from agent_mfem.agent.console_input import read_line
from agent_mfem.dsl import HeatDSL
from agent_mfem.flow.pipeline import run_from_intent, run_repair_loop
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
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _console_confirm(changes: list, rationale: str) -> bool:
    """CONFIRM 节点: 把 Agent 提的修改给用户过目再决定是否采纳。"""
    print("\n  ── Agent 建议修改 ──")
    for path, value in changes:
        print(f"    {path} = {value}")
    print(f"  理由: {rationale}")
    return read_line("  采纳? [Y/n] ").strip().lower() in ("", "y", "yes")


def _make_viewer(dsl, workdir: Path, *, title: str) -> None:
    """DISPLAY: 把最后一次成功仿真的 ParaView 输出渲染成一个独立 HTML 网页。"""
    result_dir = workdir / dsl.output.name  # 仿真把 ParaView 集合写到 <workdir>/<output.name>/
    html = workdir / "result.html"
    try:
        from display.paraview_to_html import generate_html

        generate_html(result_dir, html, title=title or dsl.output.name)
        print(f"可视化网页 → {html.relative_to(ROOT)}  (用浏览器打开)")
    except Exception as e:  # noqa: BLE001 — 仿真已成功, 出图失败不该让 demo 崩
        print(f"可视化网页生成失败: {e}")


async def main() -> None:
    _load_env()
    _setup_logging()

    enable_sanity = "--no-sanity" not in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a != "--no-sanity"]
    arg = " ".join(args).strip()
    from_intent = bool(arg) and not Path(arg).is_file()  # 文本=NL需求, 路径=现成DSL

    workdir = ROOT / "workspace" / "flow_out"
    base = ROOT / "logs" / f"flow_{time.strftime('%Y%m%d_%H%M%S')}"
    with RunLogger(path=base) as runlog:
        llm = LLMClient(logger=runlog)
        if from_intent:
            print(f"（NL → DSL → 闭环）需求: {arg}")
            state = await run_from_intent(
                arg, llm, workdir, ask_confirm=_console_confirm,
                max_attempts=5, name="flow", llm_diagnose=True,
                enable_sanity=enable_sanity,
            )
        else:
            if arg:
                dsl = HeatDSL.from_dict(json.loads(Path(arg).read_text()))
            else:
                d = json.loads((ROOT / "examples" / "steady_heat_2d.json").read_text())
                d["numerics"].setdefault("solver", {})["max_iter"] = 2  # 故意不收敛
                dsl = HeatDSL.from_dict(d)
                print("（未给输入：用 steady_heat_2d 注入 max_iter=2 演示自愈）")
            state = await run_repair_loop(
                dsl, llm, workdir, ask_confirm=_console_confirm,
                max_attempts=5, name="flow", llm_diagnose=True,
                enable_sanity=enable_sanity,
            )

    print("\n=== 闭环轨迹 ===")
    for i, t in enumerate(state["trace"], 1):
        print(f"{i:2}. {t}")

    status = state["status"]
    print(f"\n状态: {status}" + (f"  ({state.get('halt_reason')})" if status == "halt" else ""))
    if status == "done":
        out = workdir / "healed.json"
        out.write_text(json.dumps(state["dsl"].normalized(), indent=2, ensure_ascii=False))
        print(f"最终 DSL → {out.relative_to(ROOT)}  | 产物(cpp/msh)在 {workdir.relative_to(ROOT)}/")
        _make_viewer(state["dsl"], workdir, title=arg)
    print(f"LLM 往返日志 → {runlog.log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
