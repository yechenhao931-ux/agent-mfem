"""NL 测试用例:瞬态热(随时间演化)。

自然语言需求 → parse_intent(真实 ECNU LLM) → 断言生成的 DSL 是
「钢板、左侧定温、其余绝热、给了初温与时长」的 transient_heat 结构。
退出码 0=PASS / 1=FAIL,可当论文「按类别评测」的一个用例。

Run:
    python scripts/nl_test_transient.py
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

NL = (
    "一块**二维**的 10 厘米见方钢板(导热系数 50 W/(m·K),密度 7850 kg/m³,比热容 460 J/(kg·K)),"
    "初始温度 20℃。左边界突然升到 200℃ 并保持,其余三边绝热。"
    "请计算 30 分钟内的温度随时间演化。"
)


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
    f: list[str] = []
    if dsl.problem.type != "transient_heat":
        f.append(f"应为 transient_heat,实际 {dsl.problem.type}")
        return f
    d = dsl.domain
    if not (d.dim == 2 and d.size == [0.1, 0.1]):
        f.append(f"域应 2D 0.1×0.1,实际 dim={d.dim} size={d.size}")
    m = dsl.physics.material
    if m is None or m.conductivity != 50:
        f.append(f"导热系数应 50,实际 {m and m.conductivity}")
    if m is None or m.density != 7850 or m.specific_heat != 460:
        f.append(f"ρ/c 应 7850/460,实际 {m and m.density}/{m and m.specific_heat}")
    if dsl.physics.initial_temperature != 20:
        f.append(f"初温应 20,实际 {dsl.physics.initial_temperature}")
    t = dsl.numerics.time
    if t is None or t.t_end != 1800:
        f.append(f"总时长应 1800s(30min),实际 {t and t.t_end}")
    if t is None or t.dt <= 0:
        f.append("时间步 dt 应 > 0")
    left = dsl.physics.boundary.get("left")
    if left is None or left.type != "dirichlet" or left.temperature != 200:
        f.append(f"左面应 dirichlet 200℃,实际 {left}")
    return f


async def main() -> None:
    _load_env()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    def _no_ask(questions: list[str]) -> str:
        raise RuntimeError(f"NL 已完整却触发反问: {questions}")

    print(f"NL 需求:\n  {NL}\n")
    with RunLogger(path=ROOT / "logs" / "nltest_transient") as rl:
        llm = LLMClient(logger=rl)
        try:
            res = await parse_intent(llm, NL, ask_user=_no_ask)
        except Exception as e:  # noqa: BLE001
            print(f"❌ FAIL — NL→DSL 未产出合法 DSL: {e}")
            sys.exit(1)

    print("生成的 DSL:\n" + json.dumps(res.dsl.normalized(), ensure_ascii=False, indent=2))
    fails = check(res.dsl)
    if fails:
        print("\n❌ FAIL:\n  - " + "\n  - ".join(fails))
        sys.exit(1)
    print("\n✅ PASS — NL→DSL 正确生成 transient_heat(钢板/左定温/给了初温与时长/ρc)")


if __name__ == "__main__":
    asyncio.run(main())
