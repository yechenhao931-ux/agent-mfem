"""PromptTemplate: dict -> list[Message]. A Runnable, so it pipes."""

from __future__ import annotations

from agent_mfem.core.runnable import Runnable
from agent_mfem.llm.messages import Message, Role


class PromptTemplate(Runnable):
    """Chat-style prompt template.

    Each entry is a (role, template_str) pair. Template strings use Python
    str.format syntax: "{var}". Call `.invoke(vars_dict)` to materialize.
    """

    def __init__(self, messages: list[tuple[Role, str]]):
        self.messages = messages

    @classmethod
    def from_messages(cls, messages: list[tuple[str, str]]) -> "PromptTemplate":
        return cls([(r, t) for r, t in messages])

    def format(self, **kwargs) -> list[Message]:
        return [Message(role=role, content=tpl.format(**kwargs)) for role, tpl in self.messages]

    async def invoke(self, input: dict) -> list[Message]:
        return self.format(**input)
