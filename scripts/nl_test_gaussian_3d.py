"""NL 测试用例:3D 长方体上移动高斯热源(激光热点沿表面扫过)。

自然语言需求 → parse_intent(真实 ECNU LLM) → 断言生成的 DSL 是
「三维长方体钢锭、一个沿 x 移动的高斯体热源、给了 ρc 与初温时长」的
transient_heat 结构。退出码 0=PASS / 1=FAIL,可作论文「按类别评测」的一个用例。

Run:
    python scripts/nl_test_gaussian_3d.py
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
from agent_mfem.dsl.schema import GaussianSource
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger

NL = (
    "一块**三维长方体**钢锭(长 120mm × 宽 60mm × 高 40mm,导热系数 50 W/(m·K),"
    "密度 7850 kg/m³,比热容 480 J/(kg·K)),初始温度 20℃。一束激光在钢锭**顶面**形成一个"
    "移动的**高斯热点**(峰值体功率密度 1e9 W/m³,光斑半宽 σ=8mm),热点中心从 [0.01, 0.03, 0.04] 出发,"
    "以 0.05 m/s 沿长度方向(x 轴)扫过。请计算 2 秒内钢锭温度随时间的演化。"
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


def _approx(a, b, rel=0.05) -> bool:
    return a is not None and abs(a - b) <= rel * abs(b) + 1e-9


def check(dsl) -> list[str]:
    f: list[str] = []
    if dsl.problem.type != "transient_heat":
        f.append(f"应为 transient_heat,实际 {dsl.problem.type}")
        return f
    d = dsl.domain
    if not (d.dim == 3 and _approx(d.size[0], 0.12) and _approx(d.size[1], 0.06) and _approx(d.size[2], 0.04)):
        f.append(f"域应 3D 0.12×0.06×0.04,实际 dim={d.dim} size={d.size}")
    m = dsl.physics.material
    if m is None or not _approx(m.conductivity, 50):
        f.append(f"导热系数应 50,实际 {m and m.conductivity}")
    if m is None or not _approx(m.density, 7850) or not _approx(m.specific_heat, 480):
        f.append(f"ρ/c 应 7850/480,实际 {m and m.density}/{m and m.specific_heat}")
    if not _approx(dsl.physics.initial_temperature, 20):
        f.append(f"初温应 20,实际 {dsl.physics.initial_temperature}")
    t = dsl.numerics.time
    if t is None or not _approx(t.t_end, 2.0):
        f.append(f"总时长应 ~2s,实际 {t and t.t_end}")
    src = dsl.physics.source
    if not isinstance(src, GaussianSource):
        f.append(f"热源应为 gaussian,实际 {type(src).__name__}")
        return f
    if not _approx(src.amplitude, 1e9):
        f.append(f"峰值应 ~1e9,实际 {src.amplitude}")
    if not _approx(src.sigma, 0.008):
        f.append(f"σ 应 ~0.008,实际 {src.sigma}")
    if len(src.center) != 3:
        f.append(f"center 应为 3 维,实际 {src.center}")
    if src.velocity is None or len(src.velocity) != 3 or not any(v != 0 for v in src.velocity):
        f.append(f"应为移动热源(3 维 velocity≠0),实际 {src.velocity}")
    elif not _approx(src.velocity[0], 0.05):
        f.append(f"x 向速度应 ~0.05,实际 {src.velocity}")
    return f


async def main() -> None:
    _load_env()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    def _no_ask(questions: list[str]) -> str:
        raise RuntimeError(f"NL 已完整却触发反问: {questions}")

    print(f"NL 需求:\n  {NL}\n")
    with RunLogger(path=ROOT / "logs" / "nltest_gaussian_3d") as rl:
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
    print("\n✅ PASS — NL→DSL 正确生成 3D 长方体移动高斯热源(三维/移动 gaussian/ρc+初温时长)")


if __name__ == "__main__":
    asyncio.run(main())
