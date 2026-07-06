"""Deterministic query builders for the three planned Flow retrieval nodes."""

from __future__ import annotations

import json
from typing import Any

from agent_mfem.knowledge.models import KnowledgeQuery


def for_parse(intent: str, *, missing_fields: list[str] | None = None) -> KnowledgeQuery:
    missing = " ".join(missing_fields or [])
    return KnowledgeQuery(
        text=f"热仿真问题模板 边界条件 DSL 字段 {intent} {missing}".strip(),
        stage="parse",
        purpose="parse",
        filters={"missing_fields": missing_fields or []},
    )


def for_sanity(report: Any) -> KnowledgeQuery:
    issues = [
        issue.as_dict() if hasattr(issue, "as_dict") else issue
        for issue in getattr(report, "issues", [])
    ]
    return KnowledgeQuery(
        text="运行前数值检查 网格 时间步 求解器 " + json.dumps(issues, ensure_ascii=False),
        stage="sanity",
        purpose="sanity",
        filters={"issue_codes": [issue.get("code") for issue in issues]},
    )


def for_failure(report: Any, diagnosis: Any, dsl: Any) -> KnowledgeQuery:
    normalized = dsl.normalized() if hasattr(dsl, "normalized") else dsl
    problem = normalized.get("problem", {}) if isinstance(normalized, dict) else {}
    domain = normalized.get("domain", {}) if isinstance(normalized, dict) else {}
    mesh = domain.get("mesh", {}) if isinstance(domain, dict) else {}
    details = {
        "phase": getattr(diagnosis, "phase", None),
        "category": getattr(diagnosis, "category", None),
        "klass": getattr(diagnosis, "klass", None),
        "suspect_fields": getattr(diagnosis, "suspect_fields", []),
        "problem_type": problem.get("type"),
        "dim": domain.get("dim"),
        "mesh_backend": mesh.get("backend"),
        "stderr": getattr(report, "stderr", "")[-1000:],
        "compile_log": getattr(report, "compile_log", "")[-1000:],
    }
    return KnowledgeQuery(
        text="MFEM 热仿真失败诊断 修复 " + json.dumps(details, ensure_ascii=False),
        stage="diagnose",
        purpose="failure",
        filters={
            "phase": details["phase"],
            "category": details["category"],
            "error_class": details["klass"],
            "problem_type": details["problem_type"],
            "dim": details["dim"],
            "mesh_backend": details["mesh_backend"],
            "suspect_fields": details["suspect_fields"],
        },
    )
