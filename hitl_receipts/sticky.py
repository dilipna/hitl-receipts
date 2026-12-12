"""sticky_when: make a HITL `when` predicate answer the same way on resume.

HumanInTheLoopMiddleware runs the `when` predicate again when the agent resumes.
Its docs warn: "If it returns False on resume, the tool runs and the reviewer's
answer is ignored, even a reject." Predicates that read a feature flag, a policy
service, the clock or the database can flip between pause and resume.

sticky_when stores the first answer per (thread, tool call id) in the LangGraph
store and returns it on every later evaluation of the same call.
"""
from __future__ import annotations

from typing import Callable

from ._util import store_of, thread_id

NS = ("hitl_receipts", "when")


def sticky_when(pred: Callable, *, namespace: tuple[str, ...] = NS) -> Callable:
    def wrapped(request) -> bool:
        store = store_of(request)
        ns = namespace + (thread_id(request),)
        key = request.tool_call["id"]
        hit = store.get(ns, key)
        if hit is not None:
            return bool(hit.value["interrupt"])
        value = bool(pred(request))
        store.put(ns, key, {"interrupt": value, "tool": request.tool_call["name"]})
        return value

    wrapped.__name__ = f"sticky_{getattr(pred, '__name__', 'when')}"
    return wrapped
