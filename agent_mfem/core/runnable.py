"""Runnable: the LangChain-style composable primitive.

Anything that takes one input and returns one output is a Runnable. Compose
them with the `|` operator:

    chain = prompt | llm | parser
    result = await chain.invoke({"question": "..."})
"""

from __future__ import annotations

import inspect
from typing import Any, Awaitable, Callable


class Runnable:
    """Base class. Subclasses implement `invoke`."""

    async def invoke(self, input: Any) -> Any:
        raise NotImplementedError

    def __or__(self, other: "Runnable | Callable") -> "RunnableSequence":
        return RunnableSequence([self, _coerce(other)])

    def __ror__(self, other: "Runnable | Callable") -> "RunnableSequence":
        return RunnableSequence([_coerce(other), self])


class RunnableSequence(Runnable):
    """A pipeline of Runnables; output of step n feeds step n+1."""

    def __init__(self, steps: list[Runnable]):
        self.steps = steps

    async def invoke(self, input: Any) -> Any:
        x = input
        for step in self.steps:
            x = await step.invoke(x)
        return x

    def __or__(self, other):
        other = _coerce(other)
        if isinstance(other, RunnableSequence):
            return RunnableSequence(self.steps + other.steps)
        return RunnableSequence(self.steps + [other])


class RunnableLambda(Runnable):
    """Wrap any callable (sync or async) as a Runnable."""

    def __init__(self, fn: Callable[[Any], Any] | Callable[[Any], Awaitable[Any]]):
        self.fn = fn

    async def invoke(self, input: Any) -> Any:
        out = self.fn(input)
        if inspect.isawaitable(out):
            return await out
        return out


def _coerce(x: Any) -> Runnable:
    if isinstance(x, Runnable):
        return x
    if callable(x):
        return RunnableLambda(x)
    raise TypeError(f"cannot coerce {type(x).__name__} to Runnable")
