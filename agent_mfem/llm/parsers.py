"""Output parsers. All Runnables."""

from __future__ import annotations

import json
from typing import Any

from agent_mfem.core.runnable import Runnable
from agent_mfem.llm.messages import Message


def _to_text(x: Any) -> str:
    if isinstance(x, Message):
        return x.content
    if isinstance(x, str):
        return x
    return str(x)


class StrOutputParser(Runnable):
    async def invoke(self, input: Any) -> str:
        return _to_text(input)


class JsonOutputParser(Runnable):
    """Parse the assistant's text into a JSON object.

    Tolerant of ```json fences and surrounding prose.
    """

    async def invoke(self, input: Any) -> Any:
        text = _to_text(input).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
            text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            for opener, closer in (("{", "}"), ("[", "]")):
                i, j = text.find(opener), text.rfind(closer)
                if i != -1 and j > i:
                    try:
                        return json.loads(text[i : j + 1])
                    except json.JSONDecodeError:
                        continue
            raise
