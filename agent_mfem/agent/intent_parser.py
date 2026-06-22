"""intent_parser: 自然语言需求 → 稳态热 DSL (NL → DSL)。

设计 (对应 毕业论文/FLOW.md 的 intent_parser 节点):

- LLM **不写 C++,只填 JSON DSL**。每轮输出一个 JSON,带 `status`:
  - "need_info": 缺少必要的*物理*输入(尺寸/材料 k/边界/热源),附 `questions`,
    由 `ask_user` 回问用户,把回答塞回对话后继续。**不允许瞎猜物理量。**
  - "ready": 给出完整 `dsl`,交给 `SteadyHeatDSL.from_dict()` 硬校验。
- 两条修复通道:
  - 物理输入缺失 → 问用户 (need_info)。
  - JSON 结构/格式/取值非法 → 把 pydantic 报错喂回 LLM 自修复 (无需用户)。

`ask_user(questions) -> str` 抽象成回调,便于在 CLI / Flow / 测试里替换。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Callable

from pydantic import ValidationError

from agent_mfem.agent.console_input import read_line
from agent_mfem.dsl import SteadyHeatDSL
from agent_mfem.llm import JsonOutputParser, LLMClient, assistant, system, user

log = logging.getLogger(__name__)

# 提问回调: 输入若干问题,返回用户的一段自由文本回答。
AskUser = Callable[[list[str]], str]

_SYSTEM_PROMPT = """你是 MFEM 热仿真的前处理助手。把用户的自然语言需求翻译成"稳态热 DSL"(JSON)。

# 铁律
- 只输出**一个 JSON 对象**,不要解释、不要 markdown 代码块、不要写任何 C++。
- 绝不臆造物理量。导热系数 k、几何尺寸、边界条件、是否有热源——只要用户没给清楚,
  就把 status 设为 "need_info" 并在 questions 里提问,等用户补充后再产出 DSL。
- 数值离散参数(网格分辨率、单元类型、求解器)用户通常不关心,你可以自行取合理默认值,
  并在 assumptions 里说明,不必为它们提问。

# 输出格式 (每轮都必须是这个结构)
{
  "status": "need_info" | "ready",
  "questions": ["...只在 need_info 时给出,一次问清所有缺的关键物理量..."],
  "assumptions": ["...你替用户做的默认假设,如 '网格 32x32','k 按不锈钢取 16'..."],
  "dsl": { ...只在 status=ready 时给出完整 DSL... }
}

# DSL 结构 (键名/取值严格按此)
problem.type = "steady_heat"
domain: dim(2|3), shape(rectangle/box), size([Lx,Ly] 或 [Lx,Ly,Lz], 单位米),
        origin(可省默认0), mesh{element(2D:quad/tri,3D:hex/tet), resolution([每轴单元数]), refine(默认0)}
physics:
  material.conductivity = k, W/(m·K), >0
  source.value = 体热源 f, W/m^3 (默认 0 = 无内部产热)
  boundary: 以"面名"为键的对象。2D 面: left,right,bottom,top; 3D 再加 front,back。
            left=x最小面, right=x最大面, bottom/top 为 2D 的 y / 3D 的 z 方向,
            front=y最小,back=y最大(3D)。省略的面默认绝热。
            每个面取以下之一:
              {"type":"dirichlet","temperature":T}            固定温度(℃)
              {"type":"neumann","flux":q}                     固定外向热流(W/m^2),0=绝热
              {"type":"convection","h":h,"t_inf":Tinf}        对流换热(h>0, 环境温 Tinf)
numerics: fem.order(默认1), solver{type(cg/gmres/bicgstab,默认cg),
          preconditioner(none/jacobi,默认jacobi), tol(默认1e-8), max_iter(默认1000)}
output.name = ParaView 集合名(默认 "solution")

# 边界类型判断
- "固定/保持/恒定 X℃" → dirichlet
- "施加热流 / 绝热 / 隔热(=flux 0)" → neumann
- "对流 / 散热到环境 / 吹风冷却 / 自然冷却(给了 h 和环境温度)" → convection
- 适定性: 至少要有一个 dirichlet 或 convection 面,否则纯绝热无法求解——若用户只描述了绝热边界,要追问。

# 单位换算
长度统一换算成"米"(10cm→0.1, 5mm→0.005)。温度用℃。功率密度 W/m^3,热流 W/m^2,h 用 W/(m^2·K)。

# 当收到"DSL 校验失败"的反馈
那是格式/取值层面的错误,按报错修正后重新输出 ready。但如果报错根因是某个必要物理量缺失,
请改回 need_info 去问用户,不要随意填一个数。
"""


@dataclass
class ParseResult:
    dsl: SteadyHeatDSL
    assumptions: list[str] = field(default_factory=list)
    rounds: int = 0


def console_ask(questions: list[str]) -> str:
    """默认提问回调: 打印问题,从终端读一行回答 (CJK 退格安全)。"""
    print("\n[需要补充以下信息]")
    for q in questions:
        print("  ·", q)
    return read_line("> ").strip()


async def parse_intent(
    llm: LLMClient,
    intent: str,
    ask_user: AskUser = console_ask,
    max_rounds: int = 8,
) -> ParseResult:
    """把自然语言需求解析成已校验的 SteadyHeatDSL,缺信息时回问用户。"""
    messages = [system(_SYSTEM_PROMPT), user(intent)]
    parser = JsonOutputParser()
    assumptions: list[str] = []
    log.info("intent_parser 开始 | intent=%r | max_rounds=%d", intent, max_rounds)

    for r in range(1, max_rounds + 1):
        log.info("第 %d 轮: 请求 LLM 填写 DSL", r)
        reply = await llm.invoke(messages)
        try:
            data = await parser.invoke(reply)
        except json.JSONDecodeError:
            log.warning("第 %d 轮: 输出非合法 JSON,要求重出", r)
            messages += [
                assistant(reply.content),
                user("你的输出不是合法 JSON。请只输出一个符合约定结构的 JSON 对象。"),
            ]
            continue

        assumptions = data.get("assumptions") or assumptions
        if assumptions:
            log.info("第 %d 轮: 模型默认假设=%s", r, assumptions)

        if data.get("status") == "need_info" and data.get("questions"):
            questions = list(data["questions"])
            log.info("第 %d 轮: 信息不足,反问用户 %d 个问题: %s", r, len(questions), questions)
            answer = ask_user(questions)
            log.info("第 %d 轮: 收到用户补充: %r", r, answer)
            messages += [assistant(reply.content), user(f"用户补充: {answer}")]
            continue

        # status == ready (或模型直接给了 dsl): 硬校验
        dsl_data = data.get("dsl")
        if not isinstance(dsl_data, dict):
            log.warning("第 %d 轮: status=ready 但缺 dsl 字段,要求补全", r)
            messages += [
                assistant(reply.content),
                user("缺少 dsl 字段。若信息齐全请输出 status=ready 与完整 dsl;否则用 need_info 提问。"),
            ]
            continue
        try:
            dsl = SteadyHeatDSL.from_dict(dsl_data)
            log.info("第 %d 轮: DSL 校验通过,解析完成", r)
            return ParseResult(dsl=dsl, assumptions=assumptions, rounds=r)
        except ValidationError as e:
            log.warning("第 %d 轮: DSL 校验失败,喂回报错自修复 | %s", r, _brief(e))
            messages += [
                assistant(reply.content),
                user(
                    "DSL 校验失败,请修正后重新输出完整 JSON"
                    "(若根因是缺少必要物理量,改用 status=need_info 询问用户):\n" + str(e)
                ),
            ]

    log.error("intent_parser 超过 %d 轮仍未产出合法 DSL", max_rounds)
    raise RuntimeError(f"intent_parser 超过 {max_rounds} 轮仍未产出合法 DSL")


def _brief(e: ValidationError) -> str:
    """把 pydantic 报错压成一行 (字段路径 + 简短信息),便于日志查看。"""
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg', '')}")
    return "; ".join(parts) or str(e)
