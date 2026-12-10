"""dsl_fixer: the REPAIR node — propose a targeted DSL patch from a Diagnosis.

Given the current (validated) DSL and a `diagnose.Diagnosis` (category A), an LLM
proposes the *minimal* change that fixes the failure, expressed as point-path
patches. Three hard guards keep the loop from drifting:

- **Whitelist**: only paths under `Diagnosis.suspect_fields` may be edited; any
  other path is rejected and fed back (FLOW §5.3 — code-enforced, not prompt-only).
- **Re-validation**: the patched dict must pass `SteadyHeatDSL.from_dict` (so the
  same schema constraints that catch a bad value — k>0, dim↔element, BC coverage —
  apply to fixes too). A failure is fed back for another attempt.
- **Thermal conditions**: preserve prescribed boundary conditions, heat loads,
  and conductivity formulas, including when a patch replaces a parent object.

Returns a candidate DSL'; the user-facing CONFIRM step is the caller's job
(matches runner/diagnose: mechanism produces a structured result, the flow wraps it).
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from agent_mfem.agent.intent_parser import _brief, _schema_tool
from agent_mfem.diagnose import Diagnosis
from agent_mfem.dsl import FieldExpression, HeatDSL
from agent_mfem.llm import LLMClient, system, tool_response, user

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# patch tool
# ---------------------------------------------------------------------------


class PatchChange(BaseModel):
    path: str = Field(..., description="点号路径,如 'numerics.solver.max_iter' 或 'physics.boundary.top'。")
    value: Any = Field(..., description="该路径的新值(标量或对象)。")


class PatchArgs(BaseModel):
    changes: list[PatchChange] = Field(..., description="一组定向修改;仅限白名单字段。")
    rationale: str = Field(..., description="一句话说明为什么这样改能修复诊断到的问题。")


# ---------------------------------------------------------------------------
# whitelist-enforced patch application (pure)
# ---------------------------------------------------------------------------


def _allowed(path: str, whitelist: list[str]) -> bool:
    return any(path == w or path.startswith(w + ".") for w in whitelist)


def _set_path(d: Any, path: str, value: Any) -> None:
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur[int(k)] if isinstance(cur, list) else cur[k]
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def apply_patch(
    base: dict, changes: list[tuple[str, Any]], whitelist: list[str]
) -> tuple[dict | None, list[str]]:
    """Apply changes atomically. Returns (patched_dict, []) or (None, problems).

    A change is rejected if its path is outside the whitelist or cannot be
    located; on any problem nothing is applied (so the LLM redoes the whole patch).
    """
    problems = [f"{p}: 不在可改白名单 {whitelist}" for p, _ in changes if not _allowed(p, whitelist)]
    if problems:
        return None, problems
    patched = copy.deepcopy(base)
    for path, value in changes:
        try:
            _set_path(patched, path, value)
        except (KeyError, IndexError, ValueError, TypeError) as e:
            problems.append(f"{path}: 路径无法定位 ({e})")
    if problems:
        return None, problems
    return patched, []


def validate_thermal_conditions(before: HeatDSL, after: HeatDSL) -> list[str]:
    """Repairs may tune numerics, not remove heating or rewrite cooling.

    Compare validated values, not patch paths, so parent replacements cannot
    bypass the guard. Numeric material-property corrections remain available.
    Prescribed conductivity formulas, loads and BCs require corrected input.
    """
    changed = [f"physics.{name}" for name in
               ("boundary", "source", "surface_sources", "initial_temperature")
               if getattr(before.physics, name) != getattr(after.physics, name)]
    # Include source location/support: equal W/m³ in a different volume is a
    # different heat load. Keep scalar conductivity unit corrections available.
    old_regions = [(r.name, r.box, r.source) for r in before.physics.regions]
    new_regions = [(r.name, r.box, r.source) for r in after.physics.regions]
    if old_regions != new_regions:
        changed.append("physics.regions (name/box/source)")
    problems = [f"{path}: 自动修复不得改变既定热源或边界条件；请保留原始热负荷和散热条件"
                for path in changed]
    old_k = getattr(before.physics.material, "conductivity", None)
    new_k = getattr(after.physics.material, "conductivity", None)
    if old_k != new_k and any(isinstance(k, FieldExpression) for k in (old_k, new_k)):
        problems.append("physics.material.conductivity: 自动修复不得添加、删除或改写导热系数公式")
    return problems


# ---------------------------------------------------------------------------
# repair loop
# ---------------------------------------------------------------------------


@dataclass
class RepairResult:
    dsl: HeatDSL | None  # candidate DSL' (None if repair failed)
    changes: list[tuple[str, Any]] = field(default_factory=list)
    rationale: str = ""
    error: str | None = None
    rounds: int = 0


_SYSTEM_PROMPT = """你是 MFEM 稳态与瞬态热仿真 DSL 的修复器。给定一次失败的诊断(证据 + 受疑字段白名单)
和当前 DSL,提出**最小的定向修改**来修复问题。规则:
- 只能改白名单里的字段;改其他字段会被代码拒绝。
- 用 patch_dsl(changes=[{path, value}], rationale) 输出;path 用点号路径。
- 物理量必须合理(导热系数>0、对流系数 h>0 等);改完仍须是一份合法 DSL。
- 既定热源、初温、边界条件和导热系数公式不可改，即使在白名单内也会被代码拒绝。不得删掉加热、
  减小热流或把热流边界改成定温来消除温度越界；若原始输入有误，应报告而非改题。
- 对症下药,不要无关改动:
  · 不收敛 → 换求解器(cg/gmres/bicgstab)/预条件器,或加大 max_iter;
  · 超时 → 同上,必要时降低网格分辨率;
  · spatial_accuracy_insufficient → 只从证据 candidates 中选一个升阶/加密动作;
    ZZ 是无参考解的空间指标，不是真实 RMS。禁止改物理条件或放宽验收目标;
  · temporal_accuracy_insufficient → 引用时间步复算的温差和目标，按诊断采用实测的 fine_dt_s。
  · 温度越界 / NaN → 检查诊断的物理前提与材料单位；有非零热流时不能把环境温度当温度上限。"""


def _describe(dsl: HeatDSL, diag: Diagnosis, intent: str | None = None) -> str:
    root = f"根因: {diag.root_cause}\n" if diag.root_cause else ""
    requirement = f"原始用户需求（修复必须保留其物理目标）:\n{intent}\n\n" if intent else ""
    return (
        f"诊断阶段: {diag.phase} | 类别: {diag.category} | 具体: {diag.klass}\n"
        f"{root}{requirement}"
        f"证据:\n{diag.evidence}\n\n"
        f"结构化数值证据:\n{json.dumps(diag.measurements, ensure_ascii=False)}\n\n"
        f"此前尝试与结果:\n{json.dumps(diag.attempt_history, ensure_ascii=False)}\n\n"
        f"只允许修改这些字段(白名单): {diag.suspect_fields}\n\n"
        f"当前 DSL:\n{json.dumps(dsl.normalized(), ensure_ascii=False, indent=2)}\n\n"
        "请用 patch_dsl 给出最小定向修改。"
    )


async def repair(
    llm: LLMClient, dsl: HeatDSL, diag: Diagnosis, *, max_rounds: int = 6,
    candidate_validator: Callable[[HeatDSL], list[str]] | None = None,
    intent: str | None = None,
) -> RepairResult:
    """LLM 据 Diagnosis 提定向 patch(限白名单),应用并重校验,产出候选 DSL'。"""
    base = dsl.normalized()
    tool = _schema_tool("patch_dsl", "提出对 DSL 的定向修改(仅限白名单字段)。", PatchArgs)
    llm_t = llm.bind_tools([tool])
    messages = [system(_SYSTEM_PROMPT), user(_describe(dsl, diag, intent))]
    last_rejection = ""
    log.info("dsl_fixer 开始 | klass=%s | 白名单=%s", diag.klass, diag.suspect_fields)

    for r in range(1, max_rounds + 1):
        reply = await llm_t.invoke(messages)
        if not reply.tool_calls:
            messages += [reply, user("请用 patch_dsl 工具给出修改,不要直接输出文本。")]
            continue
        messages.append(reply)
        if len(reply.tool_calls) != 1:
            for call in reply.tool_calls:
                messages.append(tool_response("每轮只允许一个 patch_dsl 调用，请合并为一个候选补丁。",
                                              tool_call_id=call.id, name=call.name))
            continue
        tc = reply.tool_calls[0]
        log.info("第 %d 轮: patch_dsl(%s)", r, tc.arguments)
        if tc.name != "patch_dsl":
            messages.append(tool_response("请调用 patch_dsl", tool_call_id=tc.id, name=tc.name))
            continue

        try:
            args = PatchArgs(**tc.arguments)
        except ValidationError as e:
            messages.append(tool_response("参数错误: " + _brief(e), tool_call_id=tc.id, name=tc.name))
            continue

        changes = [(c.path, c.value) for c in args.changes]
        patched, problems = apply_patch(base, changes, diag.suspect_fields)
        if problems:
            log.info("  → 拒绝: %s", problems)
            messages.append(tool_response("; ".join(problems), tool_call_id=tc.id, name=tc.name))
            continue
        try:
            dsl2 = HeatDSL.from_dict(patched)
        except ValidationError as e:
            messages.append(
                tool_response("校验失败,请修正: " + _brief(e), tool_call_id=tc.id, name=tc.name)
            )
            continue

        problems = validate_thermal_conditions(dsl, dsl2)
        if not problems and candidate_validator is not None:
            problems = candidate_validator(dsl2)
        if problems:
            last_rejection = "; ".join(problems)
            messages.append(tool_response(last_rejection, tool_call_id=tc.id, name=tc.name))
            continue
        log.info("  → 候选修复就绪 | 改动=%s | 理由=%s", changes, args.rationale)
        return RepairResult(dsl=dsl2, changes=changes, rationale=args.rationale, rounds=r)

    log.warning("dsl_fixer 超过 %d 轮未得到有效修复", max_rounds)
    error = f"超过 {max_rounds} 轮未得到有效修复"
    if last_rejection:
        error += f": {last_rejection}"
    return RepairResult(None, [], "", error=error, rounds=max_rounds)
