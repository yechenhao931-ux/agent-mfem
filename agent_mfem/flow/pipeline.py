"""Basic closed-loop flow: SANITY_CHECK → RUN → PHYS_CHECK → DIAGNOSE → REPAIR → CONFIRM.

Wires the existing mechanisms (runner / diagnose / dsl_fixer) into a graph via
the Flow engine, following the FLOW.md §3.5.5 routing table. Each node is a thin
FnNode that reads/writes the shared `state` dict; the real work lives in the
mechanism layer. Starts from a built DSL in `state["dsl"]` (PARSE/NL→DSL can be
prepended later as another node).

    state in:  dsl, llm, workdir, [ask_confirm, max_attempts, name, timeout]
    state out: status ("done"|"halt"), halt_reason, report, diagnosis, dsl, trace

`run_repair_loop(...)` is the convenience entry; `build_flow()` returns the graph.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
from typing import Any

from pydantic import ValidationError

from agent_mfem import diagnose as diag_mod
from agent_mfem import runner
from agent_mfem import temporal
from agent_mfem import accuracy as accuracy_mod
from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.agent import console_ask, parse_intent
from agent_mfem.agent.diagnoser import refine_diagnosis
from agent_mfem.agent.dsl_fixer import RepairResult, apply_patch, repair, validate_thermal_conditions
from agent_mfem.dsl.geo import build_geo
from agent_mfem.dsl.sanity import SanityReport, sanity_check
from agent_mfem.mesh_budget import bounded_resolution, structured_dofs
from agent_mfem.dsl.schema import HeatDSL
from agent_mfem.flow.flow import END, Flow
from agent_mfem.flow.node import FnNode
from agent_mfem.repair import propose_ladder_patch, propose_sanity_patch
from agent_mfem import result_review as review_mod
from agent_mfem.result_review import ReviewPolicy


def _geo_text(dsl: Any, workdir: Any) -> str | None:
    """The .geo to hand the LLM diagnoser: read it (file mode) or regenerate it
    (generate mode); None for the builtin backend. Best-effort context only."""
    mesh = dsl.domain.mesh
    if mesh.backend != "gmsh":
        return None
    if mesh.geometry == "file":
        if not mesh.geo_file:
            return None
        p = Path(mesh.geo_file)
        for cand in ([p] if p.is_absolute() else [Path(workdir) / p, p]):
            try:
                return cand.read_text()
            except OSError:
                continue
        return None
    try:
        return build_geo(dsl)
    except Exception:  # noqa: BLE001 — geo is optional context, never block diagnosis
        return None


def _dsl_signature(dsl: Any) -> str:
    """Stable hash of a DSL state, used to detect repair oscillation."""
    return hashlib.sha1(
        json.dumps(dsl.normalized(), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _apply_proposal(dsl: Any, prop: Any, whitelist: list[str]) -> RepairResult | None:
    """Apply a tier D/H proposal through the *same* guards as the LLM path.

    Reuses `apply_patch` (whitelist + atomic apply) and `HeatDSL.from_dict`
    (schema re-validation), so the cheap deterministic tiers are not the loose
    ones. Returns None if the proposal does not survive the guards, which is the
    signal to fall through to the next tier.
    """
    patched, problems = apply_patch(dsl.normalized(), prop.changes, whitelist)
    if problems:
        return None
    try:
        dsl2 = HeatDSL.from_dict(patched)
    except ValidationError:
        return None
    if validate_thermal_conditions(dsl, dsl2):
        return None
    return RepairResult(
        dsl=dsl2, changes=prop.changes, rationale=prop.rationale, rounds=0
    )


# --- nodes (thin adapters over the mechanism layer) -------------------------


async def _parse(state: dict[str, Any]) -> dict[str, Any]:
    """PARSE: NL intent → validated DSL (parse_intent handles ASK_USER itself)."""
    try:
        def ask(questions):
            answer = (state.get("ask_user") or console_ask)(questions)
            # Only user answers can introduce a new setting; do not treat
            # example values in a model's question as requirements.
            if answer and answer.strip():
                state.setdefault("clarifications", []).append(accuracy_mod.clarification_text(questions, answer))
            return answer

        res = await parse_intent(
            state["llm"], state["intent"], ask_user=ask,
            include_state_snapshot=state.get("include_state_snapshot", True),
            max_dofs=(state.get("accuracy_policy", AccuracyPolicy()).max_dofs
                      if state.get("accuracy_policy", AccuracyPolicy()).enabled else None),
        )
        state["dsl"] = res.dsl
        if state.get("clarifications"):
            state["intent"] += "\n" + "\n".join(state["clarifications"])
            effective = accuracy_mod.constrain_policy(state["requested_accuracy_policy"], state["intent"])
            state["accuracy_policy"] = effective
            state["result_review_policy"] = review_mod.constrain_review_policy(
                state.get("requested_review_policy"), state["intent"], effective)
        state["assumptions"] = res.assumptions
        state["parsed"] = True
        state["trace"].append(f"PARSE → DSL built ({res.rounds} 轮, {len(res.assumptions)} 处默认假设)")
    except Exception as e:  # noqa: BLE001 — parse failure routes to HALT
        state["parsed"] = False
        state["parse_error"] = str(e)
        state["parse_error_status"] = getattr(e, "status_code", None)
        state["trace"].append(f"PARSE → 失败: {e}")
    if state["parsed"] and state.get("save_parsed_dsl"):
        # Freeze the validated parse before SANITY or any solver/repair step.
        path = Path(state["workdir"]) / "parsed_dsl.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state["dsl"].normalized(), indent=2, ensure_ascii=False)
                             + "\n", encoding="utf-8")
        temporary.replace(path)
    return state


async def _sanity_check(state: dict[str, Any]) -> dict[str, Any]:
    """Record pre-run evidence and bound advisory mesh proposals by resources."""
    report = sanity_check(state["dsl"])
    policy = state.get("accuracy_policy", AccuracyPolicy())
    dsl = state["dsl"]
    mesh_issues = [i for i in report.issues
                   if (i.suggestion or {}).get("field") == "domain.mesh.resolution"]
    deferred = set()
    cost = structured_dofs(dsl)
    # Keep one uniform refinement's headroom, but never silently coarsen a mesh.
    limit = max(cost or 0, policy.max_dofs // 2**dsl.domain.dim)
    state["sanity_mesh_dof_limit"] = limit if policy.enabled else None
    if mesh_issues:
        current = list(dsl.domain.mesh.resolution)
        requested = [max([current[a]] + [i.suggestion["value"][a] for i in mesh_issues])
                     for a in range(dsl.domain.dim)]
        allowed = bounded_resolution(dsl, requested, limit) if policy.enabled else requested
        if not policy.allow_mesh_refinement:
            allowed = current
        if allowed != requested:
            evidence = {"requested_resolution": requested, "allowed_resolution": allowed,
                        "estimated_dofs": structured_dofs(dsl, allowed),
                        "sanity_initial_dof_budget": limit, "actual_dof_limit": policy.max_dofs,
                        "reason": "mesh_locked" if not policy.allow_mesh_refinement else "reserve_refinement_budget"}
            state.setdefault("mesh_budget_history", []).append(evidence)
            state["trace"].append("SANITY_MESH_BUDGET → " + json.dumps(evidence))
            updated = []
            for issue in report.issues:
                if issue in mesh_issues:
                    suggestion = {**issue.suggestion, "value": allowed,
                                  "reason": "预算/需求约束下的部分建议；原分辨率警告仍未消除"}
                    if allowed == current:
                        deferred.add(issue.code)
                        suggestion = None
                    issue = replace(issue, suggestion=suggestion,
                                    message=issue.message + " Mesh adjustment limited by budget/requirement; warning retained.")
                updated.append(issue)
            report = SanityReport(updated)
    # Retain warnings as evidence, but don't ask the LLM to evade the limit by
    # altering the physical feature named by a deferred issue.
    locks = accuracy_mod.locked_paths(policy)
    for issue in report.issues:
        field = (issue.suggestion or {}).get("field") or issue.field
        if any(field == path or field.startswith(path + ".") for path in locks):
            deferred.add(issue.code)
            state["trace"].append(f"SANITY_CHECK → {issue.code}: 保留告警，{field} 已锁定")
    state["sanity_actionable"] = SanityReport([i for i in report.issues if i.code not in deferred])
    state["sanity"] = report
    state.setdefault("sanity_history", []).append(report)
    # Oscillation guard: revisiting a DSL state we already checked means the
    # repair tiers are cycling rather than converging (FLOW.md §3.5.3).
    sig = _dsl_signature(state["dsl"])
    seen = state.setdefault("sanity_signatures", [])
    state["sanity_oscillating"] = sig in seen
    seen.append(sig)
    if state["sanity_oscillating"]:
        state["trace"].append("SANITY_CHECK → 震荡(DSL 状态重复), 停止修复")
    counts = {
        "error": sum(i.level == "error" for i in report.issues),
        "warning": sum(i.level == "warning" for i in report.issues),
        "suggestion": sum(i.level == "suggestion" for i in report.issues),
    }
    if report.issues:
        state["trace"].append(
            "SANITY_CHECK → "
            f"errors={counts['error']} warnings={counts['warning']} suggestions={counts['suggestion']}"
        )
    else:
        state["trace"].append("SANITY_CHECK → ok")
    return state


async def _sanity_repair(state: dict[str, Any]) -> dict[str, Any]:
    """SANITY_REPAIR: adopt the checkers' own corrected values, else ask the LLM.

    Tier D first: every sanity check but R1 already computed the fixed value, so
    the common case needs no LLM at all. Issues that deliberately withhold a value
    (`material_out_of_range` — the right property is the user's knowledge) fall
    through to tier L, and to tier U when no LLM is configured.
    """
    state["sanity_attempts"] = state.get("sanity_attempts", 0) + 1
    actionable = state.get("sanity_actionable", state["sanity"])
    dg = _sanity_diagnosis(actionable)
    state["sanity_diagnosis"] = dg
    policy = state.get("repair_policy", "full")

    res: RepairResult | None = None
    tier = "L"
    if policy != "llm_only":
        prop = propose_sanity_patch(actionable)
        if prop is not None:
            res = _apply_proposal(state["dsl"], prop, dg.suspect_fields)
            if res is not None:
                tier = "D"
    if res is None:
        if state.get("llm") is None or policy == "deterministic_only":
            tier = "U"
            res = RepairResult(
                None, [], "", error="无确定性修复可用(需用户提供物理量或启用 LLM)"
            )
        else:
            res = await _repair_free_fields(state, dg)

    # The LLM-only repair path is subject to the same resource/requirement guard.
    if res.dsl is not None:
        res = _check_patch_locks(state, res)
    if res.dsl is not None:
        before = state["dsl"].domain.mesh
        after = res.dsl.domain.mesh
        policy = state.get("accuracy_policy", AccuracyPolicy())
        limit = state.get("sanity_mesh_dof_limit")
        cost = structured_dofs(res.dsl)
        changed_mesh = after != before
        if changed_mesh and ((not policy.allow_mesh_refinement) or
                             (limit is not None and cost is not None and cost > limit)):
            res = RepairResult(None, [], "", error="sanity_mesh_patch_exceeds_budget_or_requirement")
    state["sanity_repair"] = res
    state["sanity_tier"] = tier
    state["trace"].append(
        f"SANITY_REPAIR #{state['sanity_attempts']} [{tier}] → {res.changes}"
        if res.dsl
        else f"SANITY_REPAIR #{state['sanity_attempts']} [{tier}] → 失败: {res.error}"
    )
    return state


async def _sanity_confirm(state: dict[str, Any]) -> dict[str, Any]:
    """SANITY_CONFIRM: let the user accept or skip an advisory sanity patch."""
    ask = state.get("ask_sanity_confirm") or state.get("ask_confirm") or (
        lambda changes, rationale: True
    )
    res = state["sanity_repair"]
    confirmed = bool(ask(res.changes, res.rationale))
    state["sanity_confirmed"] = confirmed
    if confirmed and res.dsl is not None:
        state["dsl"] = res.dsl
    state["trace"].append(f"SANITY_CONFIRM → {confirmed}")
    return state


async def _run(state: dict[str, Any]) -> dict[str, Any]:
    # An older successful check must not label a newer failed solve as accurate.
    state.pop("accuracy", None)
    state.pop("accuracy_warning", None)
    state.pop("temporal_assessment", None)
    review_policy = state.get("result_review_policy")
    if review_policy is not None:
        state["result_review_status"] = "not_run"
    if review_policy is not None and state["dsl"].problem.type != "steady_heat" and review_policy.allow_mesh_changes:
        if review_policy.skip_unsupported:
            state["result_review_status"] = "skipped_transient"
            state["trace"].append("RESULT_REVIEW → 双网格审阅仅支持稳态，已按策略跳过结果审阅")
            review_policy = None
        else:
            state["result_review_status"] = "unsupported"
            state["result_review_stop_reason"] = "result_review_unsupported_transient"
            state["trace"].append("RESULT_REVIEW → 双网格审阅当前仅支持稳态；未执行求解")
            return state
    if review_policy is not None:
        try:
            if state["dsl"].numerics.solver.max_iter > review_policy.max_iterations:
                raise ValueError("initial solver exceeds iteration budget")
            if review_policy.allow_mesh_changes:
                review_mod.check_mesh_scope(state["dsl"], review_policy)
        except ValueError as exc:
            state["result_review_status"] = "unsupported"
            state["result_review_stop_reason"] = f"result_review_policy_rejected: {exc}"
            return state
    policy = state.get("accuracy_policy", AccuracyPolicy())
    estimate = policy.enabled and accuracy_mod.unsupported_reason(state["dsl"]) is None
    trace_time = policy.temporal_target_k is not None and state["dsl"].problem.type == "transient_heat"
    started = time.monotonic()
    timeout = state.get("timeout", 1200)
    if review_policy is not None:
        timeout = min(timeout, review_policy.solve_timeout)
    rep = runner.probe_dsl(
        state["dsl"], state["workdir"],
        name=state.get("name", "probe"), timeout=timeout,
        dump_solution=state.get("dump_solution", False) or bool(review_policy and review_policy.allow_mesh_changes) or trace_time,
        **({"temporal_trace": True} if trace_time else {}),
        estimate_error=estimate, max_dofs=(min(policy.max_dofs, review_policy.max_dofs)
            if review_policy and review_policy.allow_mesh_changes else policy.max_dofs if estimate else None),
    )
    state["last_run_seconds"] = time.monotonic() - started
    state["report"] = rep
    numerical_history = state.setdefault("numerical_history", [])
    numerical_history.append(review_mod.json_safe({
        "attempt": len(numerical_history), "measurements": diag_mod.numerical_context(rep, state["dsl"]),
        "changes": state.pop("pending_runtime_patch", []),
        "execution": {"ok": rep.ok, "phase": rep.phase, "timed_out": rep.timed_out},
        "seconds": state["last_run_seconds"],
    }))
    if (rep.diag or {}).get("zz_budget_exceeded"):
        state["accuracy_stop_reason"] = "accuracy_dof_budget_exhausted"
    state["trace"].append(f"RUN → phase={rep.phase}"
                          + (f" converged={rep.diag.get('converged')}" if rep.diag else ""))
    return state


async def _result_review(state: dict[str, Any]) -> dict[str, Any]:
    """Review the actual RUN result before physical/ZZ acceptance; reuse its files."""
    policy = state["result_review_policy"]
    history = state.setdefault("result_review_history", [])
    used = state.get("result_review_repairs", 0)
    bounded = policy.model_copy(update={"max_repairs": max(0, policy.max_repairs - used),
                                       "max_review_calls": max(0, policy.max_review_calls - state.get("result_review_calls", 0)),
                                       "max_spatial_checks": max(0, policy.max_spatial_checks - state.get("result_review_spatial_checks", 0)),
                                       "solve_timeout": min(policy.solve_timeout, state.get("timeout", 1200))})
    work = Path(state["workdir"])
    review_dir = work / "result_review" / f"cycle_{len(history):02d}"
    accuracy = state.get("accuracy_policy", AccuracyPolicy())
    estimate = accuracy.enabled and accuracy_mod.unsupported_reason(state["dsl"]) is None
    try:
        result = await review_mod.run_result_review(
            state["dsl"], review_dir, llm=state.get("result_review_llm") or state.get("llm"),
            policy=bounded, initial_report=state["report"], initial_workdir=work,
            initial_seconds=state.get("last_run_seconds", 0), name=state.get("name", "probe"),
            estimate_error=estimate, max_dofs=accuracy.max_dofs if estimate else None,
            ask_confirm=state.get("ask_confirm"),
            prior_history=[{**entry, "cycle": index} for index, cycle in enumerate(history)
                           for entry in cycle.get("history", [])],
        )
        history.append(result)
        state["result_review_repairs"] = used + result["repairs"]
        state["result_review_calls"] = state.get("result_review_calls", 0) + result["review_calls"]
        state["result_review_spatial_checks"] = state.get("result_review_spatial_checks", 0) + result.get("spatial_checks", 0)
        # Select only an explicitly accepted solve or the recorded best candidate.
        # Keeping the best artifacts never turns an unaccepted field into success.
        selected = result.get("selected_round", result["accepted_round"])
        if selected is None:
            selected = result["best_round"]
        if selected is None:
            selected = len(result["rounds"]) - 1
        folder = review_dir / result["rounds"][selected]["directory"]
        state["dsl"] = HeatDSL.from_dict(json.loads((folder / "dsl.json").read_text()))
        state["report"] = runner.RunReport(**json.loads((folder / "run_report.json").read_text()))
        state["last_run_seconds"] = result["rounds"][selected]["seconds"]
        review_mod.copy_solver_artifacts(folder, work, state["dsl"], state.get("name", "probe"))
        state["result_review_status"] = result["status"]
        state.pop("result_review_stop_reason", None)
        if result["status"] != "accepted":
            state["result_review_stop_reason"] = "result_review_" + result["reason"]
        state["trace"].append(f"RESULT_REVIEW → {result['status']} "
                              f"calls={result['review_calls']} repairs={result['repairs']} ({result['reason']})")
    except Exception as exc:
        state["result_review_status"] = "halt"
        state["result_review_stop_reason"] = f"result_review_failed: {type(exc).__name__}: {exc}"
        state["trace"].append(state["result_review_stop_reason"])
    review_mod.save(work / "result_review_report.json", {
        "policy": policy.model_dump(), "status": state["result_review_status"],
        "stop_reason": state.get("result_review_stop_reason"),
        "calls": state.get("result_review_calls", 0), "repairs": state.get("result_review_repairs", 0),
        "spatial_checks": state.get("result_review_spatial_checks", 0),
        "history": history,
    })
    return state


async def _phys_check(state: dict[str, Any]) -> dict[str, Any]:
    rep = state["report"]
    state["phys"] = diag_mod.phys_check(rep.diag, state["dsl"]) if rep.phase == "done" else None
    if state["phys"] is not None:
        state["trace"].append(f"PHYS_CHECK → ok={state['phys'].ok} {state['phys'].failures}")
    return state


async def _accuracy_check(state: dict[str, Any]) -> dict[str, Any]:
    policy = state.get("accuracy_policy", AccuracyPolicy())
    dsl, diag = state["dsl"], state["report"].diag or {}
    result = accuracy_mod.assess(dsl, diag, policy)
    state["accuracy"] = result
    history = state.setdefault("accuracy_history", [])
    sig = _dsl_signature(dsl)
    temporal_assessment = state.get("temporal_assessment", {})
    if temporal_assessment.get("dsl_signature") == sig:
        result.temporal_status = temporal_assessment["status"]
    repeated = any(h["dsl_signature"] == sig for h in history)
    previous = history[-1]["accuracy"]["relative_indicator"] if history else None
    if history and history[-1]["dsl"]["numerics"].get("time") != dsl.normalized()["numerics"].get("time"):
        previous = None
    history.append({
        "dsl_signature": sig, "dsl": dsl.normalized(), "accuracy": result.as_dict(),
        "ndofs": diag.get("ndofs"), "num_elements": diag.get("num_elements"),
        "run_seconds": state.get("last_run_seconds"),
        "zz": diag.get("zz"),
    })
    ratio = result.relative_indicator
    state["trace"].append(f"ACCURACY_CHECK → {result.status} ZZ={ratio} target={result.target} ({result.reason})")
    if policy.mode == "report":
        if result.status not in ("satisfied", "disabled"):
            state["accuracy_warning"] = f"ZZ {result.status}: {result.reason}; report-only, no accuracy patch"
            state["trace"].append(f"ACCURACY_WARNING → {state['accuracy_warning']}")
        return state
    if result.status in ("satisfied", "unsupported", "disabled"):
        return state
    state["accuracy_candidates"] = accuracy_mod.allowed_candidates(dsl, diag.get("ndofs"), policy)
    no_gain = ratio is not None and previous is not None and ratio >= previous * 0.99
    state["accuracy_stagnant_steps"] = state.get("accuracy_stagnant_steps", 0) + 1 if no_gain else 0
    reason = None
    if result.status == "unavailable":
        reason = "accuracy_evidence_unavailable"
    elif repeated:
        reason = "accuracy_repeated_dsl"
    elif state.get("accuracy_stagnant_steps", 0) >= 2:
        reason = "accuracy_stagnated"
    elif state.get("accuracy_attempts", 0) >= policy.max_attempts:
        reason = "accuracy_attempt_budget_exhausted"
    elif not state["accuracy_candidates"]:
        reason = ("accuracy_actions_locked_by_requirement"
                  if not policy.allow_order_increase and not policy.allow_mesh_refinement
                  else "accuracy_no_action_within_budget")
    elif (policy.strategy or "llm") == "llm" and (
            state.get("llm") is None or
            policy.strategy is None and state.get("repair_policy") == "deterministic_only"):
        reason = "accuracy_requires_llm_or_user"
    if reason:
        state["accuracy_stop_reason"] = reason
    return state


def _spatial_finished(s: dict) -> bool:
    return (s.get("accuracy_policy", AccuracyPolicy()).mode == "report"
            or s["accuracy"].status in ("satisfied", "unsupported", "disabled"))


async def _temporal_check(state: dict) -> dict:
    """One independent half-step replay. Only an explicitly adjustable trial adopts it."""
    dsl, policy = state["dsl"], state["accuracy_policy"]
    base = Path(state["workdir"])
    history = state.setdefault("temporal_history", [])
    if len(history) >= policy.temporal_max_pairs:
        state["accuracy_stop_reason"] = "temporal_pair_budget_exhausted"
        return state
    entry = {"coarse_dt_s": dsl.numerics.time.dt, "target_k": policy.temporal_target_k}
    history.append(entry)
    work = Path(tempfile.mkdtemp(prefix="temporal_pair_", dir=base))
    entry["directory"] = work.name
    name = state.get("name", "probe")
    try:
        diag = state["report"].diag
        ndofs = diag["ndofs"]
        fine = temporal.halved_dsl(dsl, ndofs)
        started = time.monotonic()
        rep = temporal.solve_half(fine, base, work, name=name, timeout=state.get("timeout", 1200),
                                  estimate_error=policy.enabled, max_dofs=policy.max_dofs)
        seconds = time.monotonic() - started
        state["numerical_history"].append(review_mod.json_safe({
            "attempt": len(state["numerical_history"]), "purpose": "temporal_half_step",
            "seconds": seconds, "execution": {"ok": rep.ok, "phase": rep.phase, "timed_out": rep.timed_out},
            "changes": [], "measurements": diag_mod.numerical_context(rep, fine),
        }))
        fine_diag = rep.diag or {}
        if not rep.ok or fine_diag.get("converged") is not True or not diag_mod.phys_check(fine_diag, fine).ok:
            raise ValueError(f"half-step solve failed physical or numerical checks ({rep.phase}): " +
                             (rep.stderr or rep.compile_log)[-400:])
        if fine_diag.get("ndofs") != ndofs or fine_diag.get("steps") != 2 * diag["steps"]:
            raise ValueError("unaligned degrees of freedom or solved times")
        entry.update(temporal.compare(base, work, dsl, ndofs))
        passed = max(entry["field_delta_k"], entry["peak_delta_k"]) <= policy.temporal_target_k
        entry["status"] = "satisfied" if passed else "needs_refinement"
        state["trace"].append(f"TEMPORAL_CHECK → {entry['status']}, "
                              f"dt={entry['coarse_dt_s']:g}/{entry['fine_dt_s']:g} s, "
                              f"field={entry['field_delta_k']:.6g} K, peak={entry['peak_delta_k']:.6g} K")
        if policy.temporal_adapt and policy.allow_time_step_change:
            if not passed and policy.temporal_strategy == "llm":
                # The fine solution has already been solved and checked. Only
                # allow its dt; publish adjusts the output stride to keep physical times.
                entry["decision_source"] = "llm"
                proposal = await _propose_measured_dt(state, fine, entry)
                entry["proposal"] = {"changes": proposal.changes, "rationale": proposal.rationale,
                                     "error": proposal.error}
                if proposal.dsl is None:
                    state["accuracy_stop_reason"] = "temporal_proposal_rejected"
                    state["trace"].append(f"TEMPORAL_REPAIR → {proposal.error}")
            confirm = state.get("ask_confirm")
            if not state.get("accuracy_stop_reason") and confirm and not confirm(
                    [("numerics.time.dt", fine.numerics.time.dt)], f"采用实测细步解，最大节点温差 {entry['field_delta_k']:.6g} K"):
                state["accuracy_stop_reason"] = "temporal_user_rejected_patch"
            if not state.get("accuracy_stop_reason"):
                temporal.publish(work, base, fine, name, with_zz=policy.enabled)
                state.update(dsl=fine, report=rep, phys=diag_mod.phys_check(fine_diag, fine), last_run_seconds=seconds)
        elif not passed:
            state["accuracy_stop_reason"] = "temporal_target_unmet_at_requested_dt"
    except (OSError, ValueError, KeyError, OverflowError, ImportError) as exc:
        entry.update(status="unavailable", reason=str(exc))
        state["accuracy_stop_reason"] = "temporal_evidence_unavailable"
        state["trace"].append(f"TEMPORAL_CHECK → unavailable: {exc}")
    finally:
        (work / temporal.TRACE).unlink(missing_ok=True)
    selected = _dsl_signature(state["dsl"])
    state["temporal_assessment"] = {"dsl_signature": selected, "status": entry["status"]}
    if state["accuracy_history"][-1]["dsl_signature"] == selected:
        state["accuracy"].temporal_status = entry["status"]
        state["accuracy_history"][-1]["accuracy"]["temporal_status"] = entry["status"]
    return state


async def _propose_measured_dt(state: dict, fine: HeatDSL, evidence: dict) -> RepairResult:
    if state.get("llm") is None:
        return RepairResult(None, [], "", error="时间步策略需要 LLM")
    before = state["dsl"]
    expected = before.normalized()
    expected["numerics"]["time"]["dt"] = fine.numerics.time.dt
    def validate(after):
        return [] if after.normalized() == expected else ["仅允许采用已经复算的细步长"]
    diagnosis = diag_mod.Diagnosis(
        phase="accuracy", category="A", klass="temporal_accuracy_insufficient",
        suspect_fields=["numerics.time.dt"],
        evidence="时间步复算超差。根据实测温差说明修改原因，用 patch_dsl 采用已验证可运行的 fine_dt_s。"
                 "保存时刻由程序对齐。\n" + json.dumps(evidence, ensure_ascii=False),
    )
    try:
        result = await repair(state["llm"], before, diagnosis, candidate_validator=validate, intent=state.get("intent"))
        if result.dsl is not None and validate(result.dsl):
            return RepairResult(None, [], "", error="时间步补丁超出允许范围")
        return result
    except Exception as exc:
        return RepairResult(None, [], "", error=f"时间步修正失败: {type(exc).__name__}")


async def _accuracy_repair(state: dict[str, Any]) -> dict[str, Any]:
    state["accuracy_attempts"] = state.get("accuracy_attempts", 0) + 1
    strategy = state.get("accuracy_policy", AccuracyPolicy()).strategy or "llm"
    candidates = state["accuracy_candidates"]
    before = state["dsl"]
    dg = accuracy_mod.diagnosis(state["accuracy"], candidates, state["accuracy_history"])
    state["accuracy_diagnosis"] = dg
    validate = lambda after: accuracy_mod.validate_candidate(before, after, candidates)
    try:
        if strategy == "llm":
            res = await repair(state["llm"], before, dg, candidate_validator=validate,
                               intent=state.get("intent"))
        else:
            candidate = accuracy_mod.select_fixed_candidate(candidates, strategy)
            changes = [(candidate["path"], candidate["value"])]
            raw, errors = apply_patch(before.normalized(), changes, dg.suspect_fields)
            res = (RepairResult(None, [], "", error="; ".join(errors)) if errors else
                   RepairResult(HeatDSL.from_dict(raw), changes,
                                f"固定策略 {strategy}：每轮优先选择首选合法动作，不可用时使用另一动作。", rounds=0))
        # Defense at the flow boundary as well (e.g. a replaced repair backend).
        if res.dsl is not None and validate(res.dsl):
            res = RepairResult(None, [], "", error="accuracy_candidate_rejected")
    except Exception as exc:  # preserve the last successful solve on API failure
        res = RepairResult(None, [], "", error=f"accuracy {strategy} failed: {type(exc).__name__}")
    state["accuracy_repair"] = res
    state["accuracy_history"][-1]["proposal"] = {
        "strategy": strategy, "candidates": candidates,
        "changes": res.changes, "rationale": res.rationale, "error": res.error,
    }
    if res.dsl is None:
        state["accuracy_stop_reason"] = f"accuracy_repair_failed: {res.error}"
    state["trace"].append(f"ACCURACY_REPAIR #{state['accuracy_attempts']} → {res.changes if res.dsl else res.error}")
    return state


async def _accuracy_confirm(state: dict[str, Any]) -> dict[str, Any]:
    res = state["accuracy_repair"]
    ask = state.get("ask_confirm") or (lambda changes, rationale: True)
    accepted = bool(ask(res.changes, res.rationale))
    state["accuracy_history"][-1]["proposal"]["accepted"] = accepted
    if accepted:
        state["dsl"] = res.dsl
        state["pending_runtime_patch"] = res.changes
    else:
        state["accuracy_stop_reason"] = "accuracy_user_rejected_patch"
    state["trace"].append(f"ACCURACY_CONFIRM → {accepted}")
    return state


def _save_accuracy(state: dict[str, Any]) -> None:
    # Independent of dump_solution; never needs a reference GF or exact function.
    if "accuracy_policy" not in state:
        return
    work = Path(state["workdir"])
    work.mkdir(parents=True, exist_ok=True)
    if (state["accuracy_policy"].temporal_target_k is not None and state.get("dsl") is not None
            and state["dsl"].problem.type == "transient_heat"):
        (work / temporal.TRACE).unlink(missing_ok=True)
    report = {
        "policy": state["accuracy_policy"].model_dump(),
        "locked_parameter_paths": accuracy_mod.locked_paths(state["accuracy_policy"]),
        "strategy": state["accuracy_policy"].strategy or "llm",
        "numerical_run_seconds": sum(item["seconds"] for item in state.get("numerical_history", [])),
        "numerical_run_count": len(state.get("numerical_history", [])),
        "result": state["accuracy"].as_dict() if state.get("accuracy") else None,
        "attempts": state.get("accuracy_attempts", 0),
        "stop_reason": state.get("accuracy_stop_reason"),
        "warning": state.get("accuracy_warning"),
        "flow_status": state["status"], "halt_reason": state.get("halt_reason"),
        "history": state.get("accuracy_history", []),
        "temporal_history": state.get("temporal_history", []),
        "mesh_budget_history": state.get("mesh_budget_history", []),
        "numerical_history": state.get("numerical_history", []),
        "sanity_issues": [i.as_dict() for i in state["sanity"].issues] if state.get("sanity") else [],
        "result_dsl_signature": state["accuracy_history"][-1]["dsl_signature"] if state.get("accuracy") else None,
        "latest_run_phase": state["report"].phase if state.get("report") else None,
        "final_dsl_signature": _dsl_signature(state["dsl"]) if state.get("dsl") else None,
    }
    (work / "accuracy_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


async def _diagnose(state: dict[str, Any]) -> dict[str, Any]:
    rule_dg = diag_mod.diagnose(state["report"], state["dsl"], state.get("phys"))
    if rule_dg is not None:
        rule_dg.attempt_history = list(state.get("numerical_history", []))
    state["rule_diagnosis"] = rule_dg  # 确定性基线(留作 ablation / 日志)
    state["trace"].append(
        f"DIAGNOSE → {rule_dg.category}/{rule_dg.klass} suspect={rule_dg.suspect_fields}"
        if rule_dg else "DIAGNOSE → None"
    )
    dg = rule_dg
    if rule_dg is not None and state.get("llm_diagnose") and state.get("llm") is not None:
        geo = _geo_text(state["dsl"], state["workdir"])
        dg = await refine_diagnosis(state["llm"], state["report"], state["dsl"], rule_dg, geo_text=geo)
        if dg is not rule_dg:
            note = f" 根因: {dg.root_cause}" if dg.root_cause else ""
            state["trace"].append(
                f"DIAGNOSE(LLM) → {dg.category}/{dg.klass} suspect={dg.suspect_fields}{note}"
            )
    state["diagnosis"] = dg
    return state


async def _repair(state: dict[str, Any]) -> dict[str, Any]:
    """REPAIR: climb the deterministic escalation ladder, else ask the LLM.

    Solver failures (`not_converged` / `timeout`) have a well-established order of
    remedies, so tier H handles them without an LLM. Classes that need a physical
    judgement call (`nan` / `out_of_bounds` / `crash`) have no ladder and fall
    through to tier L. The consumed-rung map lives in `state` so re-entry advances.
    """
    state["attempts"] = state.get("attempts", 0) + 1
    state["dsl_history"].append(state["dsl"])
    dg = state["diagnosis"]
    policy = state.get("repair_policy", "full")

    res: RepairResult | None = None
    tier = "L"
    if policy != "llm_only":
        consumed = state.setdefault("ladder", {})
        prop = propose_ladder_patch(dg.klass, state["dsl"], consumed)
        while prop is not None:
            res = _apply_proposal(state["dsl"], prop, dg.suspect_fields)
            if res is not None and _check_patch_locks(state, res).dsl is not None:
                tier = "H"
                state["ladder_step"] = prop.ladder_step
                break
            res = None
            prop = propose_ladder_patch(dg.klass, state["dsl"], consumed)
    if res is None:
        if state.get("llm") is None or policy == "deterministic_only":
            tier = "U"
            res = RepairResult(None, [], "", error="确定性阶梯已用尽且未配置 LLM")
        else:
            res = await _repair_free_fields(state, dg)

    state["repair"] = res
    state["repair_tier"] = tier
    step = f" [{tier}:{state['ladder_step']}]" if tier == "H" else f" [{tier}]"
    state["trace"].append(
        f"REPAIR #{state['attempts']}{step} → {res.changes}"
        if res.dsl
        else f"REPAIR #{state['attempts']}{step} → 失败: {res.error}"
    )
    return state


async def _confirm(state: dict[str, Any]) -> dict[str, Any]:
    ask = state.get("ask_confirm") or (lambda changes, rationale: True)
    res = state["repair"]
    state["confirmed"] = bool(ask(res.changes, res.rationale))
    if state["confirmed"]:
        state["dsl"] = res.dsl
        state["pending_runtime_patch"] = res.changes
    state["trace"].append(f"CONFIRM → {state['confirmed']}")
    return state


def _check_patch_locks(state: dict, result: RepairResult) -> RepairResult:
    if result.dsl is not None:
        errors = accuracy_mod.validate_parameter_locks(
            state["dsl"], result.dsl, state.get("accuracy_policy", AccuracyPolicy()))
        if errors:
            return RepairResult(None, [], "", error="; ".join(errors))
    return result


async def _repair_free_fields(state: dict, diagnosis) -> RepairResult:
    policy = state.get("accuracy_policy", AccuracyPolicy())
    locked = accuracy_mod.locked_paths(policy)
    if locked:
        free = [field for field in diagnosis.suspect_fields
                if not any(field == path or field.startswith(path + ".") for path in locked)]
        if not free:
            return RepairResult(None, [], "", error="诊断建议修改的参数均已锁定")
        diagnosis = replace(diagnosis, suspect_fields=free, evidence=diagnosis.evidence +
                            "\n用户锁定参数（包括父对象补丁中的子字段）：" + ", ".join(locked))
    before = state["dsl"]
    result = await repair(state["llm"], before, diagnosis, intent=state.get("intent"),
                          candidate_validator=lambda after: accuracy_mod.validate_parameter_locks(before, after, policy))
    return _check_patch_locks(state, result)


async def _done(state: dict[str, Any]) -> dict[str, Any]:
    state["status"] = "done"
    state["trace"].append("DONE ✅")
    _save_accuracy(state)
    return state


async def _halt(state: dict[str, Any]) -> dict[str, Any]:
    state["status"] = "halt"
    state["halt_reason"] = _halt_reason(state)
    state["trace"].append(f"HALT ⛔ {state['halt_reason']}")
    _save_accuracy(state)
    return state


def _halt_reason(state: dict[str, Any]) -> str:
    if state.get("result_review_stop_reason"):
        return state["result_review_stop_reason"]
    if state.get("accuracy_stop_reason"):
        return state["accuracy_stop_reason"]
    dg = state.get("diagnosis")
    if state.get("parsed") is False:
        return f"parse_failed: {state.get('parse_error')}"
    if _sanity_has_errors(state):
        if state.get("sanity_confirmed") is False:
            return "sanity_error_rejected_patch"
        if state.get("sanity_repair") and state["sanity_repair"].dsl is None:
            return f"sanity_repair_failed: {state['sanity_repair'].error}"
        return "sanity_check_failed"
    if state.get("repair") and state["repair"].dsl is None and state.get("confirmed") is None:
        return f"repair_failed: {state['repair'].error}"
    if state.get("confirmed") is False:
        return "user_rejected_patch"
    if dg is None:
        return "no_diagnosis"
    if dg.category == "B":
        return "capability_gap"
    if dg.category == "C":
        return "framework_bug (render)"
    if state.get("attempts", 0) >= state.get("max_attempts", 8):
        return "budget_exhausted"
    return "halted"


# --- edge predicates --------------------------------------------------------


def _parsed(s: dict) -> bool:
    return bool(s.get("parsed"))


def _sanity_actionable_issues(s: dict) -> list:
    report = s.get("sanity_actionable", s.get("sanity"))
    if report is None:
        return []
    return [i for i in report.issues if i.level in ("warning", "error")]


def _needs_sanity_review(s: dict) -> bool:
    """Enter SANITY_REPAIR when there is an actionable issue and budget left.

    Unlike before, an LLM is not required: the deterministic tier can fix most
    sanity issues on its own, so a run without credentials still self-heals.
    """
    if not _sanity_actionable_issues(s) or s.get("sanity_oscillating"):
        return False
    if s.get("sanity_attempts", 0) >= s.get("max_sanity_attempts", 5):
        return False
    policy = s.get("repair_policy", "full")
    if policy != "llm_only" and propose_sanity_patch(s.get("sanity_actionable", s["sanity"])) is not None:
        return True
    return s.get("llm") is not None and policy != "deterministic_only"


def _sanity_has_errors(s: dict) -> bool:
    report = s.get("sanity")
    return report is not None and any(i.level == "error" for i in report.issues)


def _sanity_repaired(s: dict) -> bool:
    return s["sanity_repair"].dsl is not None


def _sanity_confirmed(s: dict) -> bool:
    return bool(s.get("sanity_confirmed"))


def _ran_ok(s: dict) -> bool:
    return s["report"].phase == "done"


def _phys_ok(s: dict) -> bool:
    return s.get("phys") is not None and s["phys"].ok


def _can_repair(s: dict) -> bool:
    dg = s.get("diagnosis")
    return dg is not None and dg.category == "A" and s.get("attempts", 0) < s.get("max_attempts", 8)


def _repaired(s: dict) -> bool:
    return s["repair"].dsl is not None


def _confirmed(s: dict) -> bool:
    return bool(s.get("confirmed"))


# --- graph ------------------------------------------------------------------


def _sanity_diagnosis(report: Any) -> diag_mod.Diagnosis:
    issues = [i for i in report.issues if i.level in ("warning", "error")]
    payload = [i.as_dict() for i in issues]
    suspects: list[str] = []
    for issue in issues:
        suggestion = issue.suggestion or {}
        field = suggestion.get("field") or issue.field
        if field not in suspects:
            suspects.append(field)
    codes = ",".join(i.code for i in issues) or "sanity_issue"
    return diag_mod.Diagnosis(
        phase="sanity",
        category="A",
        klass=codes,
        evidence=(
            "SANITY_CHECK 在运行前发现 warning/error。请优先采用 issue.suggestion "
            "里的建议字段和值;不要改变用户物理意图(例如不要为了过检查而改热源 sigma)。\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        ),
        suspect_fields=suspects,
        root_cause="运行前定量 sanity check 发现 DSL 的数值设置可能不可靠。",
    )


def build_flow(with_parse: bool = False, *, enable_sanity: bool = True) -> Flow:
    """The closed-loop graph (FLOW.md §3.5.5, basic version).

    with_parse=True prepends a PARSE node (NL intent → DSL) so the flow runs the
    full NL→DSL→Run→Diagnose→Repair chain; otherwise it starts from state["dsl"].
    enable_sanity=False bypasses the pre-run SANITY_CHECK branch for ablation.
    A result_review_policy in state enables LLM algebraic review after each RUN,
    before physical/ZZ acceptance; absent/None preserves the existing routing.
    """
    f = Flow()
    nodes = [
        ("run", _run), ("phys_check", _phys_check), ("diagnose", _diagnose),
        ("result_review", _result_review),
        ("accuracy_check", _accuracy_check), ("accuracy_repair", _accuracy_repair),
        ("temporal_check", _temporal_check),
        ("accuracy_confirm", _accuracy_confirm),
        ("repair", _repair), ("confirm", _confirm), ("done", _done), ("halt", _halt),
    ]
    if enable_sanity:
        nodes = [
            ("sanity_check", _sanity_check), ("sanity_repair", _sanity_repair),
            ("sanity_confirm", _sanity_confirm),
        ] + nodes
    if with_parse:
        nodes = [("parse", _parse)] + nodes
    for name, fn in nodes:
        f.add(FnNode(name, fn))
    if with_parse:
        f.set_entry("parse")
        f.add_edge("parse", "sanity_check" if enable_sanity else "run", _parsed)
        f.add_edge("parse", "halt")  # parse failed
    else:
        f.set_entry("sanity_check" if enable_sanity else "run")
    if enable_sanity:
        f.add_edge("sanity_check", "sanity_repair", _needs_sanity_review)
        f.add_edge("sanity_check", "halt", _sanity_has_errors)
        f.add_edge("sanity_check", "run")
        f.add_edge("sanity_repair", "sanity_confirm", _sanity_repaired)
        f.add_edge("sanity_repair", "halt", _sanity_has_errors)
        f.add_edge("sanity_repair", "run")
        f.add_edge("sanity_confirm", "sanity_check", _sanity_confirmed)
        f.add_edge("sanity_confirm", "halt", _sanity_has_errors)
        f.add_edge("sanity_confirm", "run")
    f.add_edge("run", "halt", lambda s: bool(s.get("accuracy_stop_reason") or s.get("result_review_stop_reason")))
    f.add_edge("run", "result_review", lambda s: (s.get("result_review_policy") is not None
                                                  and s.get("result_review_status") != "skipped_transient"
                                                  and _ran_ok(s)))
    f.add_edge("run", "phys_check", _ran_ok)
    f.add_edge("run", "diagnose")  # compile/run failure
    f.add_edge("result_review", "halt", lambda s: bool(s.get("result_review_stop_reason")))
    f.add_edge("result_review", "phys_check")
    f.add_edge("phys_check", "accuracy_check", _phys_ok)
    f.add_edge("phys_check", "diagnose")
    f.add_edge("accuracy_check", "temporal_check", lambda s: _spatial_finished(s)
               and s.get("accuracy_policy", AccuracyPolicy()).temporal_target_k is not None
               and s["dsl"].problem.type == "transient_heat"
               and s["accuracy"].temporal_status != "satisfied")
    f.add_edge("accuracy_check", "done", _spatial_finished)
    f.add_edge("accuracy_check", "halt", lambda s: bool(s.get("accuracy_stop_reason")))
    f.add_edge("accuracy_check", "accuracy_repair")
    f.add_edge("temporal_check", "halt", lambda s: bool(s.get("accuracy_stop_reason")))
    f.add_edge("temporal_check", "accuracy_check", lambda s: s["accuracy_policy"].temporal_adapt and s["accuracy_policy"].allow_time_step_change)
    f.add_edge("temporal_check", "done")
    f.add_edge("accuracy_repair", "halt", lambda s: bool(s.get("accuracy_stop_reason")))
    f.add_edge("accuracy_repair", "accuracy_confirm")
    f.add_edge("accuracy_confirm", "halt", lambda s: bool(s.get("accuracy_stop_reason")))
    f.add_edge("accuracy_confirm", "sanity_check" if enable_sanity else "run")
    f.add_edge("diagnose", "repair", _can_repair)
    f.add_edge("diagnose", "halt")  # category B/C or budget exhausted
    f.add_edge("repair", "confirm", _repaired)
    f.add_edge("repair", "halt")
    f.add_edge("confirm", "sanity_check" if enable_sanity else "run", _confirmed)
    f.add_edge("confirm", "halt")
    f.add_edge("done", END)
    f.add_edge("halt", END)
    return f


async def run_repair_loop(
    dsl: Any,
    llm: Any,
    workdir: Any,
    *,
    ask_confirm: Any = None,
    ask_sanity_confirm: Any = None,
    max_attempts: int = 8,
    name: str = "probe",
    timeout: float = 1200,
    llm_diagnose: bool = False,
    enable_sanity: bool = True,
    max_sanity_attempts: int = 5,
    repair_policy: str = "full",
    dump_solution: bool = False,
    accuracy_policy: AccuracyPolicy | None = None,
    result_review_policy: ReviewPolicy | None = None,
    result_review_llm: Any = None,
) -> dict[str, Any]:
    """Drive the closed loop from a built DSL until DONE or HALT.

    llm_diagnose=True turns on the LLM enrichment in the DIAGNOSE node (reads
    DSL + geo + logs); False keeps it rule-only (deterministic baseline).
    result_review_policy enables proactive post-solve review; result_review_llm
    optionally separates its client/log from parsing and other repair calls.
    """
    state = {
        "dsl": dsl, "llm": llm, "workdir": workdir, "ask_confirm": ask_confirm,
        "ask_sanity_confirm": ask_sanity_confirm,
        "max_attempts": max_attempts, "name": name, "timeout": timeout,
        "llm_diagnose": llm_diagnose,
        "enable_sanity": enable_sanity,
        "max_sanity_attempts": max_sanity_attempts,
        "repair_policy": repair_policy,
        "dump_solution": dump_solution,
        "accuracy_policy": accuracy_policy or AccuracyPolicy(),
        "result_review_policy": review_mod.constrain_review_policy(result_review_policy, "", accuracy_policy),
        "result_review_llm": result_review_llm,
        "attempts": 0, "trace": [], "dsl_history": [],
    }
    return await build_flow(enable_sanity=enable_sanity).run(state)


async def run_from_intent(
    intent: str,
    llm: Any,
    workdir: Any,
    *,
    ask_user: Any = None,
    ask_confirm: Any = None,
    ask_sanity_confirm: Any = None,
    max_attempts: int = 8,
    name: str = "probe",
    timeout: float = 1200,
    llm_diagnose: bool = False,
    enable_sanity: bool = True,
    max_sanity_attempts: int = 5,
    repair_policy: str = "full",
    dump_solution: bool = False,
    include_state_snapshot: bool = True,
    save_parsed_dsl: bool = False,
    accuracy_policy: AccuracyPolicy | None = None,
    result_review_policy: ReviewPolicy | None = None,
    result_review_llm: Any = None,
) -> dict[str, Any]:
    """Full chain: NL intent → DSL → closed loop, until DONE or HALT."""
    effective = accuracy_mod.constrain_policy(accuracy_policy or AccuracyPolicy(), intent)
    state = {
        "intent": intent, "llm": llm, "workdir": workdir,
        "include_state_snapshot": include_state_snapshot, "save_parsed_dsl": save_parsed_dsl,
        "ask_user": ask_user, "ask_confirm": ask_confirm,
        "ask_sanity_confirm": ask_sanity_confirm,
        "max_attempts": max_attempts, "name": name, "timeout": timeout,
        "llm_diagnose": llm_diagnose,
        "enable_sanity": enable_sanity,
        "max_sanity_attempts": max_sanity_attempts,
        "repair_policy": repair_policy,
        "dump_solution": dump_solution,
        "accuracy_policy": effective,
        "requested_accuracy_policy": accuracy_policy or AccuracyPolicy(), "requested_review_policy": result_review_policy,
        "result_review_policy": review_mod.constrain_review_policy(result_review_policy, intent, effective), "result_review_llm": result_review_llm,
        "attempts": 0, "trace": [], "dsl_history": [],
    }
    return await build_flow(with_parse=True, enable_sanity=enable_sanity).run(state)
