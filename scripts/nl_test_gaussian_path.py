"""NL 测试用例:自定义路径的移动高斯热源(激光按折线扫过)。

自然语言需求 → parse_intent(真实 ECNU LLM) → 断言生成的 DSL 是
「二维钢板、高斯热源沿 path 折线移动、给了 ρc 与初温时长」的 transient_heat 结构。
退出码 0=PASS / 1=FAIL,可作论文「按类别评测」的一个用例。

Run:
    python scripts/nl_test_gaussian_path.py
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
    "一块 10cm×10cm 的**二维**钢板(导热系数 50 W/(m·K),密度 8000 kg/m³,比热容 400 J/(kg·K)),"
    "初始温度 20℃。一束激光形成的**高斯热点**(峰值体功率密度 1e8 W/m³,光斑半宽 σ=8mm)按一条**折线路径**扫过板面:"
    "第 0 秒在 [0.02, 0.02],第 0.5 秒移动到 [0.08, 0.02],第 1.0 秒再移动到 [0.08, 0.08]。"
    "请计算 1 秒内钢板温度随时间的演化。"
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


def _approx(a, b, rel=0.05, atol=1e-3) -> bool:
    return a is not None and abs(a - b) <= rel * abs(b) + atol


def _pt_approx(p, q) -> bool:
    return p is not None and len(p) == len(q) and all(_approx(a, b) for a, b in zip(p, q))


def check(dsl) -> list[str]:
    f: list[str] = []
    if dsl.problem.type != "transient_heat":
        return [f"应为 transient_heat,实际 {dsl.problem.type}"]
    d = dsl.domain
    if not (d.dim == 2 and _approx(d.size[0], 0.1) and _approx(d.size[1], 0.1)):
        f.append(f"域应 2D 0.1×0.1,实际 dim={d.dim} size={d.size}")
    m = dsl.physics.material
    if m is None or not _approx(m.conductivity, 50) or m.density is None or m.specific_heat is None:
        f.append(f"材料应 k=50 且有 ρ/c,实际 {m}")
    if not _approx(dsl.physics.initial_temperature, 20):
        f.append(f"初温应 20,实际 {dsl.physics.initial_temperature}")
    t = dsl.numerics.time
    if t is None or not _approx(t.t_end, 1.0):
        f.append(f"总时长应 ~1s,实际 {t and t.t_end}")
    src = dsl.physics.source
    if not isinstance(src, GaussianSource):
        return f + [f"热源应为 gaussian,实际 {type(src).__name__}"]
    if not _approx(src.amplitude, 1e8):
        f.append(f"峰值应 ~1e8,实际 {src.amplitude}")
    if not _approx(src.sigma, 0.008):
        f.append(f"σ 应 ~0.008,实际 {src.sigma}")
    if src.path is None:
        f.append(f"应为自定义路径(path),实际 center={src.center} velocity={src.velocity}")
        return f
    if len(src.path) < 3:
        f.append(f"路径应 ≥3 路点,实际 {len(src.path)}")
    else:
        if not _pt_approx(src.path[0].point, [0.02, 0.02]):
            f.append(f"首路点应 [0.02,0.02],实际 {src.path[0].point}")
        if not _pt_approx(src.path[-1].point, [0.08, 0.08]):
            f.append(f"末路点应 [0.08,0.08],实际 {src.path[-1].point}")
        if not _approx(src.path[-1].t, 1.0):
            f.append(f"末路点时刻应 ~1.0,实际 {src.path[-1].t}")
    return f


async def main() -> None:
    _load_env()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    def _no_ask(questions: list[str]) -> str:
        raise RuntimeError(f"NL 已完整却触发反问: {questions}")

    print(f"NL 需求:\n  {NL}\n")
    with RunLogger(path=ROOT / "logs" / "nltest_gaussian_path") as rl:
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
    print("\n✅ PASS — NL→DSL 正确生成自定义路径高斯热源(二维/path 折线/ρc+初温时长)")


if __name__ == "__main__":
    asyncio.run(main())
