"""Reference-free spatial accuracy evidence and bounded numerical-only patches.

ZZ is an indicator, not true RMS or a certified error bound. Supports the DSL's
scalar heat diffusion (steady/transient, material-aligned regions). Transient
checks cover all solved time steps, not temporal discretization error.
Policy is outside HeatDSL so an LLM cannot lower its own acceptance threshold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_mfem.diagnose import Diagnosis
from agent_mfem.dsl.schema import HeatDSL


class AccuracyPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    enabled: bool = True
    mode: Literal["report", "adaptive"] = "adaptive"
    relative_target: float = Field(0.02, gt=0, lt=1)
    max_attempts: int = Field(2, ge=0, le=5)
    max_order: int = Field(4, ge=1, le=8)
    max_dofs: int = Field(200_000, ge=1)
    allow_order_increase: bool = True
    allow_mesh_refinement: bool = True


def unsupported_reason(dsl: HeatDSL) -> str | None:
    # All currently validated HeatDSL problems use scalar, positive conductivity
    # and material-fitted meshes. Do not extrapolate this to arbitrary thermal PDEs.
    if dsl.problem.type not in ("steady_heat", "transient_heat"):
        return "unsupported_heat_equation"
    return None


def constrain_policy(policy: AccuracyPolicy, intent: str) -> AccuracyPolicy:
    """Conservative NL guard, not a general semantic constraint parser.

    Mentioned order/mesh settings are frozen unless an explicit matching
    refinement permission is recognized. Negative instructions take precedence.
    API/DSL callers can use the two policy flags directly.
    """
    text = intent.lower()
    order_named = bool(re.search(r"阶|\border\b|\bp\s*=|\bp\d+\b|finite.element", text))
    mesh_named = bool(re.search(r"网格|加密|\bmesh\b|refin", text))
    # Scope a directive up to the next directive/sentence, so "保持物理条件不变"
    # is not an action prohibition and long conditional permissions still work.
    directives = re.compile(
        r"不(?:允许|可以|可|能|得|应)|禁止|不得|不要|无[需须]|不(?:再|额外)|"
        r"不(?=(?:做|进行|均匀|网格|有限元)*(?:加密|升阶))|允许|可以|可|"
        r"\b(?:do\s+not\s+allow|not\s+allow|never\s+allow|no|not|never|allow(?:ed)?)\b"
    )
    actions = (r"升阶|\border increase\b", r"加密|\brefin\w*")
    permitted, denied = [False, False], [False, False]
    for sentence in re.split(r"[。；;\n]|(?<!\d)\.(?!\d)", text):
        matches = list(directives.finditer(sentence))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(sentence)
            segment = sentence[match.start():end]
            target = permitted if match.group() in ("允许", "可以", "可", "allow", "allowed") else denied
            for action, pattern in enumerate(actions):
                target[action] |= bool(re.search(pattern, segment))
        for index, pattern in enumerate(actions):
            denied[index] |= bool(re.search("(?:" + pattern + r")(?:\s|和|与|及|、|加密|升阶|均|都|一律|也)*"
                                            r"(?:不允许|不可以|不可|禁止|不得|不能)", sentence))
    # Explicitly fixed fields remain locked even if a later permission conflicts.
    fields = (r"(?:(?:有限元)?阶(?:数|次)|[一二三四五六七八1-8]阶(?:有限元)?)", r"网格")
    field_list = r"(?:\s|初始|计算|有限元|网格|阶数|阶次|密度|分辨率|和|与|及|、|的)*"
    for index, field in enumerate(fields):
        for clause in re.split(r"[，,。；;\n]", text):
            locked = (re.search(r"(?:固定|不得(?:改变|调整|修改)|不(?:改变|调整|修改))" + field_list + field, clause)
                      or re.search(r"保持" + field_list + field + field_list + r"不变", clause)
                      or re.search(field + field_list + r"(?:保持不变|固定|(?:不可|不得)(?:改变|调整|修改))", clause))
            denied[index] |= bool(locked)
    p_permission, h_permission = permitted
    p_denied, h_denied = denied
    return policy.model_copy(update={
        "allow_order_increase": policy.allow_order_increase and not p_denied and (not order_named or p_permission),
        "allow_mesh_refinement": policy.allow_mesh_refinement and not h_denied and (not mesh_named or h_permission),
    })


@dataclass
class AccuracyResult:
    status: str  # satisfied | needs_refinement | unavailable | unsupported | disabled
    reason: str
    target: float
    relative_indicator: float | None = None
    estimator: str = "ZZ_gradient_energy"
    scope: str = "spatial_indicator_only_not_true_RMS_or_physics_acceptance"
    temporal_status: str = "not_applicable"
    sample_count: int = 1
    worst_time: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _relative(raw: dict) -> float | None:
    if not isinstance(raw, dict) or raw.get("status") != "ok":
        return None
    values = [raw.get(k) for k in ("error_estimate", "energy_norm")]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        return None
    error, norm = values
    if norm <= 1e-12 and error > 0:
        return None
    value = error / norm if norm > 0 else 0.0
    return value if math.isfinite(value) else None


def assess(dsl: HeatDSL, diag: dict | None, policy: AccuracyPolicy) -> AccuracyResult:
    transient = dsl.problem.type == "transient_heat"
    details = {"temporal_status": "not_assessed" if transient else "not_applicable",
               "sample_count": 0 if transient else 1}
    def result(status, reason, relative=None):
        return AccuracyResult(status, reason, policy.relative_target, relative, **details)
    if not policy.enabled:
        return result("disabled", "explicitly disabled")
    reason = unsupported_reason(dsl)
    if reason:
        return result("unsupported", reason)
    raw = (diag or {}).get("zz")
    if not isinstance(raw, dict) or raw.get("status") != "ok":
        return result("unavailable", "missing/invalid ZZ evidence")
    if (diag or {}).get("converged") is False:
        return result("unavailable", "unconverged solution")
    if transient:
        count = raw.get("sample_count")
        steps = int(dsl.numerics.time.t_end / dsl.numerics.time.dt + .5)
        worst_time = raw.get("worst_time")
        if (raw.get("sampling") != "all_solved_steps" or type(count) is not int
                or count != steps or count < 1 or type(raw.get("invalid_samples")) is not int
                or raw.get("invalid_samples") != 0
                or raw.get("temporal_error_assessed") is not False
                or type(worst_time) not in (int, float) or not math.isfinite(worst_time)
                or not 0 < worst_time <= steps * dsl.numerics.time.dt + 1e-10):
            return result("unavailable", "incomplete/invalid transient spatial coverage")
        details.update(sample_count=count, worst_time=worst_time)
        relative = _relative(raw.get("worst_sample"))
        final = _relative(raw.get("final_sample"))
        if final is None or relative is None or final > relative + 1e-12:
            return result("unavailable", "invalid worst/final transient sample")
    else:
        relative = _relative(raw)
    if relative is None:
        return result("unavailable", "non-finite/negative evidence or indeterminate energy scale")
    status = "satisfied" if relative <= policy.relative_target else "needs_refinement"
    return result(status, "maximum per-step spatial ZZ; time error NOT assessed" if transient
                  else "relative ZZ recovery indicator versus configured target", relative)


def allowed_candidates(dsl: HeatDSL, ndofs: int, policy: AccuracyPolicy) -> list[dict]:
    """One global p increment or one uniform h refinement; conservative DOF forecast.

    Runtime also enforces an actual DOF ceiling before solving. Resolution is
    intentionally not used: Gmsh resolution is only a density hint.
    """
    if type(ndofs) is not int or ndofs < 1:
        return []
    p, dim = dsl.numerics.fem.order, dsl.domain.dim
    candidates = []
    for path, value, growth in (
        ("numerics.fem.order", p + 1, ((p + 1) / p) ** dim),
        ("domain.mesh.refine", dsl.domain.mesh.refine + 1, 2 ** dim),
    ):
        if path == "numerics.fem.order" and not policy.allow_order_increase:
            continue
        if path == "domain.mesh.refine" and not policy.allow_mesh_refinement:
            continue
        estimate = math.ceil(ndofs * growth)
        if estimate <= policy.max_dofs and (path != "numerics.fem.order" or value <= policy.max_order):
            candidates.append({"path": path, "value": value, "estimated_dofs": estimate})
    return candidates


def validate_candidate(before: HeatDSL, after: HeatDSL, candidates: list[dict]) -> list[str]:
    # Compare whole normalized objects, not only tool argument paths. This also
    # rejects no-ops, multi-action patches, and changes to physics/solver/outputs.
    for candidate in candidates:
        expected = before.normalized()
        keys = candidate["path"].split(".")
        node = expected
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = candidate["value"]
        if after.normalized() == expected:
            return []
    return ["只能采用 candidates 中一个完整动作；不得降阶、粗化、修改物理/求解器或越过预算"]


def diagnosis(result: AccuracyResult, candidates: list[dict], history: list[dict]) -> Diagnosis:
    return Diagnosis(
        phase="accuracy", category="A", klass="spatial_accuracy_insufficient",
        suspect_fields=[c["path"] for c in candidates],
        root_cause="求解和基本物理检查已通过，但无参考解的 ZZ 空间指标未达到目标。",
        evidence=(
            "这是离散精度改进，不是编译/收敛失败；ZZ 不是 RMS 或严格误差上界。"
            "结合当前 DSL、局部指标和历次效果选择一个 candidates 动作：提高全局阶次或均匀加密。"
            "平滑解可考虑升阶；局部复杂梯度可考虑加密，但指标本身不能保证哪个动作更好。"
            "禁止修改物理条件、求解器容差、目标阈值；修改必须实际重算验证。\n"
            "瞬态指标是所有求解步的最差空间指标，不是时间误差；保持时间步、时间区间不变，重新计算整个过程。\n"
            + json.dumps({"accuracy": result.as_dict(), "candidates": candidates,
                          "history": history[-3:]}, ensure_ascii=False)
        ),
    )
