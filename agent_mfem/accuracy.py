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
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_mfem.diagnose import Diagnosis
from agent_mfem.dsl.schema import HeatDSL


class AccuracyPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    enabled: bool = True
    mode: Literal["report", "adaptive"] = "adaptive"
    # None preserves legacy deterministic_only callers. An explicit strategy
    # controls accuracy decisions independently of ordinary failure repair.
    strategy: Literal["llm", "p_first", "h_first"] | None = None
    relative_target: float = Field(0.02, gt=0, lt=1)
    max_attempts: int = Field(2, ge=0, le=5)
    max_order: int = Field(4, ge=1, le=8)
    max_dofs: int = Field(200_000, ge=1)
    allow_order_increase: bool = True
    allow_mesh_refinement: bool = True
    allow_time_step_change: bool = True
    allow_solver_tol_change: bool = True
    allow_max_iter_change: bool = True
    temporal_strategy: Literal["halve", "llm"] = "halve"
    temporal_target_k: float | None = Field(None, gt=0)
    temporal_max_pairs: int = Field(3, ge=1, le=5)
    initial_parameters: tuple[Literal["mesh", "order", "dt", "solver_tol", "max_iter"], ...] = ()
    temporal_adapt: bool = True


def unsupported_reason(dsl: HeatDSL) -> str | None:
    # All currently validated HeatDSL problems use scalar, positive conductivity
    # and material-fitted meshes. Do not extrapolate this to arbitrary thermal PDEs.
    if dsl.problem.type not in ("steady_heat", "transient_heat"):
        return "unsupported_heat_equation"
    return None


_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?"
_ASSIGN = r"\s*(?:(?:初始值|初值|起始值|提示|取值|设定|指定|设置|采用|使用|取|用|设|定|等于|为|是|is|of|=|:|约)\s*)*"
_MESH = r"(?:网格(?:划分|密度|分辨率|参数|大小|尺寸|数量|数)?|密度参数|单元尺寸|特征长度|(?:mesh|grid)(?:\s+(?:resolution|density|size))?|resolution)"
_ORDER = r"(?:有限元阶(?:数|次)?|阶数|阶次|(?:fem[. ])?order|(?<![a-z0-9])p(?=\s*[=:\d]))"
_DT = r"(?:时间步(?:长)?|步长|time[- ]?step(?:\s+size)?|δ\s*t|(?<![a-z])dt(?![a-z]))"
_TOL = r"(?:求解器容差|相对容差|收敛容差|solver tolerance|relative tolerance|\btol\b)"
_ITER = r"(?:最大迭代次数|最多迭代次数|迭代(?:次数|上限|预算)|max(?:imum)?[ _-]?(?:iterations|iter)\b)"
_ORDER_VALUE = r"(?:[一二三四五六七八1-8]\s*阶(?!时间|精度|后向|隐式|欧拉|微分|方程|导数)(?:\s*h1)?(?:有限元)?|(?<![a-z0-9])p[1-8](?![a-z0-9]))"
_INITIAL = r"(?:初始|起始|初值|initial(?:ly)?|starting)"
_CHANGE = r"(?:调整|调节|修改|更改|变更|优化|改变|加密|升阶|减小|减半|缩小|重新分配|adjust|change|refine|halve|reduce)"
_LOCK = r"(?:固定|锁定|不得|禁止|不可以|不可|不能|不要|不许|不允许|不变|不调整|不改变|保持|保留|fixed|locked|must not|do not|unchanged)"
# Limit modifiers to their own parameter, including in a sentence that names several.
_SETTING = "|".join((_MESH, _ORDER, _DT, _TOL, _ITER))
_GAP = rf"(?:(?!{_SETTING})[^，,。;；、\n]){{0,34}}?"


def _setting_flags(text: str, label: str, value: str = _NUMBER, reverse: str = "") -> tuple[bool, bool, bool]:
    assignment = label + _ASSIGN + value
    named = bool(re.search(assignment, text) or (reverse and re.search(reverse, text)))
    subject = "(?:" + label + ("|" + reverse if reverse else "") + ")"
    initial_prefix = r"(?:\s|的|值|采用|使用|选用|给定|建议|参考|计算|有限元|取|设为|为|the|value|of)*"
    initial = re.search(_INITIAL + initial_prefix + subject + "|" + subject + _GAP + r"(?:作为|为|是|as)\s*" + _INITIAL
                        + "|" + subject + r"\s*(?:的)?(?:初始值|初值|起始值)", text)
    allowed = re.search(r"(?:允许|可以|可根据|可按|可自适应|allow(?:ed)?|may|can)" + _GAP
                        + "(?:" + _CHANGE + _GAP + subject + "|" + subject + _GAP + _CHANGE + ")", text)
    lock_prefix = r"(?:\s|的|数值|初始|计算|当前|时间积分|有限元|求解器|the|a|this|" + _CHANGE + r")*"
    locked = re.search(_LOCK + lock_prefix + subject + "|" + subject + _GAP + r"(?:固定|锁定|不变|不得修改|不可修改|fixed|locked|unchanged)", text)
    locked = locked or re.search(r"\bno\s+(?:changes?\s+to\s+(?:the\s+)?" + subject
                                 + "|" + subject + r"\s+changes?)\b", text)
    local = r"(?:" + assignment + ("|" + reverse if reverse else "") + ")" + _GAP
    trailing = re.search(local + r"(?:[,，(]\s*)?(?:(?:仅)?(?:作|作为)?初始值|允许调整|可调整|允许修改)"
                         r"(?=\s*[)。.,;；，、\n]|\s*$)", text)
    prior_group = re.search(local + r"(?:[^。;；\n]{0,100}(?:,\s*(?:均|都)(?:为|是)|[。.]\s*(?:上述(?:参数|数值)|这些)(?:均|都)?(?:为|是)))"
                            r"(?:起始|初始)(?:设置|值|参数)", text)
    locked = locked or re.search(r"保留[^,。;；\n]{1,18}(?:和|与|及|、)" + subject, text)
    return named, bool(initial or allowed or trailing or prior_group), bool(locked)


def constrain_policy(policy: AccuracyPolicy, intent: str) -> AccuracyPolicy:
    """Resolve permissions from user text, independently of numbers filled by the parser."""
    text = unicodedata.normalize("NFKC", intent).lower().replace("\\delta", "δ")
    text = re.sub(r"(?<![。；;\n])\n(?!\n)", " ", text)
    text = text.replace("\\(", "").replace("\\)", "").replace("\\,", " ").replace("**", "")
    text = re.sub(r"不是不可修改的|并非不可修改的", "可调整的", text)
    # Treat a numeric mesh vector as one value for clause-scoped modifiers.
    text = re.sub(r"[\[(]\s*(\d+(?:\s*[,，]\s*\d+){1,2})\s*[\])]",
                  lambda m: re.sub(r"\s*[,，]\s*", "×", m[1]), text)
    mesh_vector = r"\d+(?:\s*[×x*]\s*\d+){1,2}"
    # Expand lists of fields governed by one explicit lock (e.g. 固定网格、阶数和时间步).
    def expand_lock(match):
        return "，".join("固定" + label for label in re.findall(_SETTING, match[1]))
    text = re.sub(r"(?:固定|锁定)\s*((?:" + _SETTING + r")(?:\s*(?:和|与|及|、|and)\s*(?:" +
                  _SETTING + r"))+)", expand_lock, text)
    mesh_named, mesh_override, mesh_locked = _setting_flags(
        text, _MESH, reverse=mesh_vector + r"\s*(?:的)?\s*(?:均匀|结构化|四边形|三角形|六面体|四面体|\s)*(?:网格|mesh|grid)")
    order_named, order_override, order_locked = _setting_flags(text, _ORDER, reverse=_ORDER_VALUE)
    time_named, time_override, time_locked = _setting_flags(
        text, _DT, reverse=_NUMBER + r"\s*(?:ms|s|秒|毫秒)\s*(?:为|的|as (?:the )?)\s*" + _DT)
    tol_named, tol_override, tol_locked = _setting_flags(text, _TOL)
    iter_named, iter_override, iter_locked = _setting_flags(text, _ITER)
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
    initial = policy.initial_parameters
    dt_allowed = policy.allow_time_step_change and not time_locked and (not time_named or time_override or "dt" in initial)
    return policy.model_copy(update={
        "allow_time_step_change": dt_allowed,
        "temporal_adapt": policy.temporal_adapt and dt_allowed,
        "allow_order_increase": policy.allow_order_increase and not (p_denied or order_locked)
                                and (not order_named or p_permission or order_override or "order" in initial),
        "allow_mesh_refinement": policy.allow_mesh_refinement and not (h_denied or mesh_locked)
                                 and (not mesh_named or h_permission or mesh_override or "mesh" in initial),
        "allow_solver_tol_change": policy.allow_solver_tol_change and not tol_locked and (not tol_named or tol_override or "solver_tol" in initial),
        "allow_max_iter_change": policy.allow_max_iter_change and not iter_locked and (not iter_named or iter_override or "max_iter" in initial),
    })


def locked_paths(policy: AccuracyPolicy) -> list[str]:
    return [path for path, allowed in (
        ("domain.mesh", policy.allow_mesh_refinement),
        ("numerics.fem.order", policy.allow_order_increase),
        ("numerics.time.dt", policy.allow_time_step_change),
        ("numerics.solver.tol", policy.allow_solver_tol_change),
        ("numerics.solver.max_iter", policy.allow_max_iter_change),
    ) if not allowed]


def validate_parameter_locks(before: HeatDSL, after: HeatDSL, policy: AccuracyPolicy) -> list[str]:
    """Check actual field values, even when a patch replaces an entire parent object."""
    errors = []
    for path in locked_paths(policy):
        old, new = before, after
        for key in path.split("."):
            old, new = getattr(old, key, None), getattr(new, key, None)
        if old != new:
            errors.append(f"用户锁定参数 {path}，必须保持原值")
    return errors


def constrain_input_dsl(policy: AccuracyPolicy, raw: dict) -> AccuracyPolicy:
    """For a user-supplied JSON file, inspect only explicitly written keys."""
    mesh = raw.get("domain", {}).get("mesh", {})
    numerics = raw.get("numerics", {})
    present = {"mesh": "resolution" in mesh or "refine" in mesh,
               "order": "order" in numerics.get("fem", {}),
               "dt": "dt" in (numerics.get("time") or {}),
               "solver_tol": "tol" in numerics.get("solver", {}),
               "max_iter": "max_iter" in numerics.get("solver", {})}
    fields = {"mesh": "allow_mesh_refinement", "order": "allow_order_increase",
              "dt": "allow_time_step_change", "solver_tol": "allow_solver_tol_change",
              "max_iter": "allow_max_iter_change"}
    changes = {fields[key]: False for key, supplied in present.items()
               if supplied and key not in policy.initial_parameters}
    if "allow_time_step_change" in changes:
        changes["temporal_adapt"] = False
    return policy.model_copy(update=changes)


def clarification_text(questions: list[str], answer: str) -> str:
    """Attach a bare number to a single unambiguous field, without copying suggested values."""
    if len(questions) == 1 and re.fullmatch(r"[\d\s.,，\[\]()×x*+e-]+(?:ms|s|秒|毫秒)?", answer.strip(), re.I):
        labels = [name for pattern, name in ((_MESH, "网格"), (_ORDER, "阶数"), (_DT, "时间步长"),
                  (_ITER, "迭代上限"), (_TOL, "求解器容差")) if re.search(pattern, questions[0].lower())]
        if len(labels) == 1:
            return labels[0] + "=" + answer
    return answer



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
    return result(status, "maximum per-step spatial ZZ (time-step sensitivity reported separately)" if transient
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


def select_fixed_candidate(candidates: list[dict], strategy: str) -> dict | None:
    """Select only from the already filtered legal actions, with no model call.

    The preferred action is chosen on every round, falling back only when it is
    unavailable (permissions, order or DOF cap). This is not an alternating policy.
    """
    paths = ("numerics.fem.order", "domain.mesh.refine")
    if strategy == "h_first":
        paths = paths[::-1]
    elif strategy != "p_first":
        raise ValueError(f"Not a fixed accuracy strategy: {strategy}")
    return next((c for path in paths for c in candidates if c["path"] == path), None)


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
