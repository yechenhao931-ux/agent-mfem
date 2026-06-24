"""NL 测试用例:基体 + 内嵌块(多热源)。

自然语言需求 → parse_intent(真实 ECNU LLM) → 断言生成的 DSL 是
「钢基体 + 两个内嵌铜质热源块 + 六面对流」的 matrix+inclusions 结构。
退出码 0=PASS / 1=FAIL,可直接进 CI 或当论文「按类别评测」的一个用例。

Run:
    python scripts/nl_test_inclusions.py
需要 .env 里的 ECNU 凭据。
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.agent import parse_intent
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger

# --- 测试输入:一段完整、无歧义的自然语言需求 ------------------------------
NL = (
    "一个 5 米见方的钢制立方体,钢的导热系数 50 W/(m·K)。立方体内部埋有两个铜质发热块(铜导热系数 400 W/(m·K)):第一个发热块占据 x、y、z 三个方向各从 1 米到 2 米的范围;第二个占据各从 3 米到 4 米的范围;两个发热块的体积发热功率都是 50000 W/m³。立方体六个外表面都与 20℃ 的环境对流换热,对流换热系数 10 W/(m²·K)。求稳态温度场。"
)

# --- 期望结构(断言,不查名字/顺序,只查物理结构) -------------------------
EXPECT_BOXES = {(1, 1, 1, 2, 2, 2), (3, 3, 3, 4, 4, 4)}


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


def check(dsl) -> list[str]:
    """返回失败项列表;空=通过。"""
    f: list[str] = []
    d = dsl.domain
    if not (d.dim == 3 and d.size == [5.0, 5.0, 5.0]):
        f.append(f"域应 3D 5×5×5,实际 dim={d.dim} size={d.size}")
    if d.mesh.backend != "gmsh" or d.mesh.geometry != "generate":
        f.append(f"应走 gmsh/generate,实际 {d.mesh.backend}/{d.mesh.geometry}")

    regs = dsl.physics.regions
    if len(regs) != 3:
        f.append(f"应 3 个 region(1 背景 + 2 热源),实际 {len(regs)}")
        return f  # 数量都不对,后面不必查
    bg = [r for r in regs if r.box is None]
    inc = [r for r in regs if r.box is not None]
    if len(bg) != 1:
        f.append(f"应恰 1 个背景材料(无 box),实际 {len(bg)}")
    elif abs(bg[0].conductivity - 50) > 1e-6:
        f.append(f"背景 k 应 50,实际 {bg[0].conductivity}")

    boxes = {tuple(int(round(x)) for x in r.box) for r in inc}
    if boxes != EXPECT_BOXES:
        f.append(f"内嵌块 box 应 {EXPECT_BOXES},实际 {boxes}")
    if any(r.source == 0 for r in inc):
        f.append("两个内嵌块都应带体热源(source≠0)")
    if any(abs(r.conductivity - 400) > 1e-6 for r in inc):
        f.append(f"内嵌块 k 应 400,实际 {[r.conductivity for r in inc]}")

    bc = dsl.physics.boundary
    convs = [s for s in bc.values() if s.type == "convection"]
    if len(convs) != 6:
        f.append(f"应 6 面对流,实际 {len(convs)}")
    elif any(abs(s.t_inf - 20) > 1e-6 for s in convs):
        f.append("对流环境温度应均为 20℃")
    return f


async def main() -> None:
    _load_env()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    def _no_ask(questions: list[str]) -> str:
        raise RuntimeError(f"NL 已完整却触发反问(说明描述不够明确): {questions}")

    print(f"NL 需求:\n  {NL}\n")
    with RunLogger(path=ROOT / "logs" / "nltest_incl") as rl:
        llm = LLMClient(logger=rl)
        try:
            res = await parse_intent(llm, NL, ask_user=_no_ask)
        except Exception as e:  # noqa: BLE001 — 解析失败即用例失败
            print(f"❌ FAIL — NL→DSL 未产出合法 DSL: {e}")
            sys.exit(1)

    print("生成的 DSL:\n" + json.dumps(res.dsl.normalized(), ensure_ascii=False, indent=2))
    fails = check(res.dsl)
    if fails:
        print("\n❌ FAIL:\n  - " + "\n  - ".join(fails))
        sys.exit(1)
    print("\n✅ PASS — NL→DSL 正确生成 matrix+inclusions(钢基体 + 2 内嵌铜热源块 + 六面对流)")


if __name__ == "__main__":
    asyncio.run(main())
