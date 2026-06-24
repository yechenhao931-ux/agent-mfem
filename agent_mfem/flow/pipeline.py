"""Basic closed-loop flow: RUN → PHYS_CHECK → DIAGNOSE → REPAIR → CONFIRM → RUN.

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

from pathlib import Path
from typing import Any

from agent_mfem import diagnose as diag_mod
from agent_mfem import runner
from agent_mfem.agent import console_ask, parse_intent
from agent_mfem.agent.diagnoser import refine_diagnosis
from agent_mfem.agent.dsl_fixer import repair
from agent_mfem.dsl.geo import build_geo
from agent_mfem.flow.flow import END, Flow
from agent_mfem.flow.node import FnNode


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


# --- nodes (thin adapters over the mechanism layer) -------------------------


async def _parse(state: dict[str, Any]) -> dict[str, Any]:
    """PARSE: NL intent → validated DSL (parse_intent handles ASK_USER itself)."""
    try:
        res = await parse_intent(
            state["llm"], state["intent"], ask_user=state.get("ask_user") or console_ask
        )
        state["dsl"] = res.dsl
        state["assumptions"] = res.assumptions
        state["parsed"] = True
        state["trace"].append(f"PARSE → DSL built ({res.rounds} 轮, {len(res.assumptions)} 处默认假设)")
    except Exception as e:  # noqa: BLE001 — parse failure routes to HALT
        state["parsed"] = False
        state["parse_error"] = str(e)
        state["trace"].append(f"PARSE → 失败: {e}")
    return state


async def _run(state: dict[str, Any]) -> dict[str, Any]:
    rep = runner.probe_dsl(
        state["dsl"], state["workdir"],
        name=state.get("name", "probe"), timeout=state.get("timeout", 120),
    )
    state["report"] = rep
    state["trace"].append(f"RUN → phase={rep.phase}"
                          + (f" converged={rep.diag.get('converged')}" if rep.diag else ""))
    return state


async def _phys_check(state: dict[str, Any]) -> dict[str, Any]:
    rep = state["report"]
    state["phys"] = diag_mod.phys_check(rep.diag, state["dsl"]) if rep.phase == "done" else None
    if state["phys"] is not None:
        state["trace"].append(f"PHYS_CHECK → ok={state['phys'].ok} {state['phys'].failures}")
    return state


async def _diagnose(state: dict[str, Any]) -> dict[str, Any]:
    rule_dg = diag_mod.diagnose(state["report"], state["dsl"], state.get("phys"))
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
    state["attempts"] = state.get("attempts", 0) + 1
    state["dsl_history"].append(state["dsl"])
    res = await repair(state["llm"], state["dsl"], state["diagnosis"])
    state["repair"] = res
    if res.dsl is not None:
        state["dsl"] = res.dsl
    state["trace"].append(
        f"REPAIR #{state['attempts']} → {res.changes}" if res.dsl else f"REPAIR #{state['attempts']} → 失败: {res.error}"
    )
    return state


async def _confirm(state: dict[str, Any]) -> dict[str, Any]:
    ask = state.get("ask_confirm") or (lambda changes, rationale: True)
    res = state["repair"]
    state["confirmed"] = bool(ask(res.changes, res.rationale))
    state["trace"].append(f"CONFIRM → {state['confirmed']}")
    return state


async def _done(state: dict[str, Any]) -> dict[str, Any]:
    state["status"] = "done"
    state["trace"].append("DONE ✅")
    return state


async def _halt(state: dict[str, Any]) -> dict[str, Any]:
    state["status"] = "halt"
    state["halt_reason"] = _halt_reason(state)
    state["trace"].append(f"HALT ⛔ {state['halt_reason']}")
    return state


def _halt_reason(state: dict[str, Any]) -> str:
    dg = state.get("diagnosis")
    if state.get("parsed") is False:
        return f"parse_failed: {state.get('parse_error')}"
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
    if state.get("attempts", 0) >= state.get("max_attempts", 5):
        return "budget_exhausted"
    return "halted"


# --- edge predicates --------------------------------------------------------


def _parsed(s: dict) -> bool:
    return bool(s.get("parsed"))


def _ran_ok(s: dict) -> bool:
    return s["report"].phase == "done"


def _phys_ok(s: dict) -> bool:
    return s.get("phys") is not None and s["phys"].ok


def _can_repair(s: dict) -> bool:
    dg = s.get("diagnosis")
    return dg is not None and dg.category == "A" and s.get("attempts", 0) < s.get("max_attempts", 5)


def _repaired(s: dict) -> bool:
    return s["repair"].dsl is not None


def _confirmed(s: dict) -> bool:
    return bool(s.get("confirmed"))


# --- graph ------------------------------------------------------------------


def build_flow(with_parse: bool = False) -> Flow:
    """The closed-loop graph (FLOW.md §3.5.5, basic version).

    with_parse=True prepends a PARSE node (NL intent → DSL) so the flow runs the
    full NL→DSL→Run→Diagnose→Repair chain; otherwise it starts from state["dsl"].
    """
    f = Flow()
    nodes = [
        ("run", _run), ("phys_check", _phys_check), ("diagnose", _diagnose),
        ("repair", _repair), ("confirm", _confirm), ("done", _done), ("halt", _halt),
    ]
    if with_parse:
        nodes = [("parse", _parse)] + nodes
    for name, fn in nodes:
        f.add(FnNode(name, fn))
    if with_parse:
        f.set_entry("parse")
        f.add_edge("parse", "run", _parsed)
        f.add_edge("parse", "halt")  # parse failed
    else:
        f.set_entry("run")
    f.add_edge("run", "phys_check", _ran_ok)
    f.add_edge("run", "diagnose")  # compile/run failure
    f.add_edge("phys_check", "done", _phys_ok)
    f.add_edge("phys_check", "diagnose")
    f.add_edge("diagnose", "repair", _can_repair)
    f.add_edge("diagnose", "halt")  # category B/C or budget exhausted
    f.add_edge("repair", "confirm", _repaired)
    f.add_edge("repair", "halt")
    f.add_edge("confirm", "run", _confirmed)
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
    max_attempts: int = 5,
    name: str = "probe",
    timeout: float = 120,
    llm_diagnose: bool = False,
) -> dict[str, Any]:
    """Drive the closed loop from a built DSL until DONE or HALT.

    llm_diagnose=True turns on the LLM enrichment in the DIAGNOSE node (reads
    DSL + geo + logs); False keeps it rule-only (deterministic baseline).
    """
    state = {
        "dsl": dsl, "llm": llm, "workdir": workdir, "ask_confirm": ask_confirm,
        "max_attempts": max_attempts, "name": name, "timeout": timeout,
        "llm_diagnose": llm_diagnose,
        "attempts": 0, "trace": [], "dsl_history": [],
    }
    return await build_flow().run(state)


async def run_from_intent(
    intent: str,
    llm: Any,
    workdir: Any,
    *,
    ask_user: Any = None,
    ask_confirm: Any = None,
    max_attempts: int = 5,
    name: str = "probe",
    timeout: float = 120,
    llm_diagnose: bool = False,
) -> dict[str, Any]:
    """Full chain: NL intent → DSL → closed loop, until DONE or HALT."""
    state = {
        "intent": intent, "llm": llm, "workdir": workdir,
        "ask_user": ask_user, "ask_confirm": ask_confirm,
        "max_attempts": max_attempts, "name": name, "timeout": timeout,
        "llm_diagnose": llm_diagnose,
        "attempts": 0, "trace": [], "dsl_history": [],
    }
    return await build_flow(with_parse=True).run(state)
