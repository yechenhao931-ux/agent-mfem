"""Load and validate version-controlled JSON knowledge cards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_mfem.knowledge.models import KnowledgeCard


def load_cards(root: str | Path) -> list[KnowledgeCard]:
    """Recursively load ``*.json`` cards and reject duplicate ids."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"knowledge card directory does not exist: {root}")

    cards: list[KnowledgeCard] = []
    seen: dict[str, Path] = {}
    for path in sorted(root.rglob("*.json")):
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            card = KnowledgeCard.model_validate(item)
            if card.id in seen:
                raise ValueError(f"duplicate knowledge card id {card.id!r}: {seen[card.id]} and {path}")
            seen[card.id] = path
            cards.append(card)
    if not cards:
        raise ValueError(f"no knowledge cards found under {root}")
    return cards
