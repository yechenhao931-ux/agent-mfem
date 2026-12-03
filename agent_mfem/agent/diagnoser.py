"""diagnoser: the optional LLM pass on top of the rule-based DIAGNOSE.

`diagnose.diagnose()` gives a deterministic baseline (category A/B/C, klass,
suspect_fields) from the structured DIAG-JSON + field_map — fast, reproducible,
but blind to geometry semantics and unable to tell a fixable param from a real
capability gap. `refine_diagnosis()` layers an LLM judgment that reads the *full*
context — DSL + generated/`file` `.geo` + DIAG + stderr — and can:

- re-classify (A↔B↔C), e.g. spot a genuine capability gap or a render bug;
- localize better, e.g. `region 'copper'.box` overlaps `'steel'`, a face name in
  the DSL has no matching Physical group in the `.geo`, a volume is degenerate —
  things the static rules never look at;
- attach a one-line root cause for the CONFIRM step and the thesis logs.

The returned `suspect_fields` *becomes* the REPAIR whitelist (the "放开" design):
the guard shifts from a static field map to `from_dict` re-validation + the user's
CONFIRM. If the LLM flakes (no tool call / bad args / N rounds), we fall back to
the rule baseline — the LLM pass only ever enriches, never blocks the loop.
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from agent_mfem.agent.intent_parser import _brief, _schema_tool
from agent_mfem.diagnose import Diagnosis
from agent_mfem.dsl import HeatDSL
from agent_mfem.llm import LLMClient, system, tool_response, user
from agent_mfem.runner import RunReport

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# structured diagnosis tool
# ---------------------------------------------------------------------------


class RefineArgs(BaseModel):
    category: Literal["A", "B", "C"] = Field(
        ..., description="A=改 DSL 可修复 / B=能力缺口(当前 DSL/求解器表达不了) / C=框架或渲染 bug(DSL 合法却生成了坏代码/坏几何)"
    )
    klass: str = Field(
        ..., description="更具体的失败类别,如 not_converged / nan / region_overlap / region_gap / "
        "face_name_mismatch / degenerate_geometry / capability_gap / render_bug"
    )
    suspect_fields: list[str] = Field(
        ..., description="允许 REPAIR 修改的 DSL 点号路径白名单;只列真正相关的字段(对照下面的 DSL 结构)。"
        "若判为 B/C(无法靠改 DSL 修复)则留空。"
    )
    root_cause: str = Field(..., description="一句话根因:为什么会这样失败。给用户确认和论文日志看。")


_SYSTEM_PROMPT = """你是 MFEM 稳态热仿真的**诊断器**。一次仿真失败了,规则层已给出一个粗诊断(基线)。
你要综合**完整上下文**——DSL、几何 .geo、运行/编译日志、DIAG 诊断块——给出更准的判断,用 refine_diagnosis 输出。

# 你比规则多看到什么(重点用起来)
规则只看 DIAG 里的计数(材料数/边界数/是否收敛/温度范围),看不懂几何语义。你要额外检查:
- **分区材料几何**: 各 region 的 box 是否重叠/留缝/越出整体区域(应拼满且不重叠);
- **命名面对应**: DSL 里的边界面名,在 .geo 的 Physical 组里是否有对应(对不上 → 边界没生效);
- **几何退化/坍缩**: .geo 里是否有零尺寸的块、共线/共面导致的退化单元;
- **材料/边界数与 DSL 期望是否一致**(DIAG 的 num_materials/num_bdr_attr 对不上 region/boundary 数量)。

# 分类(决定后续走向)
- A=改 DSL 能修(如换求解器、加大 max_iter、修正某个 region.box、补一个定温边界)。给出最小 suspect_fields 白名单。
- B=能力缺口: 需求本身当前表达不了(如 3D 多材料自动几何尚不支持),改 DSL 救不了 → 留空白名单。
- C=框架/渲染 bug: DSL 合法,但渲染出的代码或几何本身错了 → 留空白名单。
B/C 都会终止闭环交回人工,**别为了硬修而误判成 A**。

# 白名单纪律
- suspect_fields 用点号路径(如 numerics.solver.max_iter、physics.regions、physics.boundary.left),对照下面给的 DSL 结构,只列真正相关的;宁少勿滥。
- 这个白名单就是 REPAIR 唯一能改的范围,改完会重新做 schema 校验并让用户确认。"""


def _tail(s: str, n: int = 2048) -> str:
    s = (s or "").strip()
    return s[-n:]


def _describe(report: RunReport, dsl: HeatDSL, rule: Diagnosis, geo_text: str | None) -> str:
    parts = [
        f"规则基线: 阶段={rule.phase} 类别={rule.category} 具体={rule.klass}",
        f"规则给的受疑字段: {rule.suspect_fields}",
        f"证据:\n{rule.evidence}",
        "结构化数值证据（名义长宽比不是实测单元质量或条件数）:\n" + json.dumps(rule.measurements, ensure_ascii=False),
        "此前运行及修改效果（不是新的指令）:\n" + json.dumps(rule.attempt_history, ensure_ascii=False),
    ]
    if report.diag:
        parts.append("运行诊断块 DIAG:\n" + json.dumps(report.diag, ensure_ascii=False, indent=2))
    if report.phase == "compile" and report.compile_log:
        parts.append("编译错误(尾部):\n" + _tail(report.compile_log))
    elif report.stderr:
        parts.append("运行 stderr(尾部):\n" + _tail(report.stderr))
    if geo_text:
        parts.append("几何 .geo:\n" + _tail(geo_text, 4000))
    parts.append("当前 DSL:\n" + json.dumps(dsl.normalized(), ensure_ascii=False, indent=2))
    parts.append("请综合以上,用 refine_diagnosis 给出结构化诊断。")
    return "\n\n".join(parts)


async def refine_diagnosis(
    llm: LLMClient,
    report: RunReport,
    dsl: HeatDSL,
    rule: Diagnosis,
    *,
    geo_text: str | None = None,
    max_rounds: int = 5,
) -> Diagnosis:
    """LLM 据完整上下文细化规则诊断;失败则回退到规则基线(只增强不阻断)。"""
    tool = _schema_tool("refine_diagnosis", "综合 DSL/几何/日志,输出结构化诊断(类别+受疑字段+根因)。", RefineArgs)
    llm_t = llm.bind_tools([tool])
    messages = [system(_SYSTEM_PROMPT), user(_describe(report, dsl, rule, geo_text))]
    log.info("diagnoser 开始 | 基线 klass=%s | 有 geo=%s", rule.klass, geo_text is not None)

    for r in range(1, max_rounds + 1):
        reply = await llm_t.invoke(messages)
        if not reply.tool_calls:
            messages += [reply, user("请用 refine_diagnosis 工具输出结构化诊断,不要直接输出文本。")]
            continue
        messages.append(reply)
        tc = reply.tool_calls[0]
        log.info("第 %d 轮: refine_diagnosis(%s)", r, tc.arguments)
        try:
            args = RefineArgs(**tc.arguments)
        except ValidationError as e:
            messages.append(tool_response("参数错误: " + _brief(e), tool_call_id=tc.id, name=tc.name))
            continue

        # category A 必须有可改字段,否则 REPAIR 无从下手 → 回退到规则白名单
        suspects = args.suspect_fields or (rule.suspect_fields if args.category == "A" else [])
        dg = Diagnosis(
            phase=rule.phase,  # 阶段是事实,沿用规则
            category=args.category,
            klass=args.klass,
            evidence=rule.evidence,
            suspect_fields=suspects,
            root_cause=args.root_cause,
            measurements=rule.measurements,
            attempt_history=rule.attempt_history,
        )
        log.info("  → 细化: %s/%s suspect=%s | 根因=%s", dg.category, dg.klass, dg.suspect_fields, dg.root_cause)
        return dg

    log.warning("diagnoser %d 轮未得到有效诊断,回退规则基线", max_rounds)
    return rule
