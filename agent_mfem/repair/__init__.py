"""Layered repair policy: the D / H / L / U tier ladder.

`policy.RepairProposal` is the shared shape; each module fills one tier:

- `deterministic` — tier D for L1 sanity issues (adopt the computed value,
  with cross-check conflict merging).
- `ladder` — tier H for L2 runtime failures (fixed escalation order, with the
  rung persisted so re-entry advances instead of looping).

Tier L is the existing `agent.dsl_fixer.repair`; tier U hands back to the user.
"""

from agent_mfem.repair.deterministic import (
    ACTIONABLE_LEVELS,
    autofix_schema,
    propose_sanity_patch,
    propose_schema_patch,
    schema_error_guidance,
    unresolved_sanity_issues,
)
from agent_mfem.repair.ladder import LADDER_CLASSES, propose_ladder_patch
from agent_mfem.repair.policy import RepairProposal, Tier

__all__ = [
    "ACTIONABLE_LEVELS",
    "autofix_schema",
    "LADDER_CLASSES",
    "RepairProposal",
    "Tier",
    "propose_ladder_patch",
    "propose_sanity_patch",
    "propose_schema_patch",
    "schema_error_guidance",
    "unresolved_sanity_issues",
]
