"""RepairProposal: the common currency of the four-tier repair ladder.

Every layer (L0 schema / L1 sanity / L2 runtime) proposes repairs in the same
shape, so the flow dispatches them uniformly in a fixed order — **D → H → L → U**:

- **D** deterministic — the detector already computed the unique correct value.
- **H** heuristic ladder — no unique answer, but a fixed escalation order.
- **L** llm — needs domain judgement; falls through to `agent.dsl_fixer.repair`.
- **U** user — the answer is the user's physical knowledge; ask, never guess.

A proposal carries `changes` in the same ``[(path, value), ...]`` shape that
`dsl_fixer.apply_patch` consumes, so the D/H tiers reuse the *same* whitelist and
schema re-validation guards as the LLM path — the cheap tiers are not the loose ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Tier = Literal["D", "H", "L", "U"]


@dataclass(frozen=True)
class RepairProposal:
    """One repair suggestion, tagged with the tier that produced it."""

    tier: Tier
    changes: list[tuple[str, Any]] = field(default_factory=list)
    rationale: str = ""
    ask: str = ""  # tier "U": the question to put to the user
    ladder_step: str = ""  # tier "H": which rung was consumed
