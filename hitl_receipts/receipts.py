"""ApprovalReceipts: one receipt per tool call, written before the tool runs.

List it LAST in `middleware=[...]` so it wraps only the tool itself (wrap hooks
nest; the first middleware wraps all the others).

For every tool call that reaches the tool it records, in the LangGraph store:
  proposed   digest of the arguments in the model's AIMessage
  executed   digest of the arguments that actually reached the tool
  edited     whether those differ (a reviewer edit)
  result     digest of the tool's output
  prev/hash  a per-thread hash chain, so a missing or altered receipt is detectable

and it refuses to run the same tool call twice:
  * receipt "done"    -> return the recorded result instead of running again
  * receipt "started" -> the process died mid-call; raise ReceiptConflict and let
                         a human decide, because the tool may already have acted.
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage

from ._util import digest, store_of, thread_id

NS = ("hitl_receipts", "calls")
HEAD = "__head__"


class ReceiptConflict(RuntimeError):
    pass


def _proposed_args(state: Any, call_id: str) -> dict | None:
    messages = state.get("messages", []) if isinstance(state, dict) else getattr(state, "messages", [])
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                if tc.get("id") == call_id:
                    return tc.get("args")
    return None


class ApprovalReceipts(AgentMiddleware):
    def __init__(self, namespace: tuple[str, ...] = NS):
        super().__init__()
        self.namespace = namespace
        self._guard = threading.Lock()
        self._locks: dict = {}
        self._alocks: dict = {}

    # The sync and async hooks share everything except how they talk to the store.
    def _replay_or_conflict(self, hit, call):
        rec = hit.value
        if rec["state"] == "done":
            return ToolMessage(content=rec["content"], tool_call_id=call["id"], name=call["name"],
                               status=rec.get("status", "success"))
        raise ReceiptConflict(f"tool call {call['id']} ({call['name']}) started but never finished; "
                              "it may already have acted. Resolve by hand before resuming.")

    @staticmethod
    def _started(request) -> dict:
        call = request.tool_call
        proposed = _proposed_args(request.state, call["id"])
        return {"tool": call["name"], "call_id": call["id"], "proposed": digest(proposed),
                "executed": digest(call["args"]), "edited": proposed != call["args"],
                "state": "started", "ts": time.time()}

    @staticmethod
    def _done(rec: dict, result, head) -> dict:
        # Linked at completion, under a per-thread lock: parallel tool calls (ToolNode runs
        # them concurrently) would otherwise read the same head and fork the chain.
        content = result.content if isinstance(result, ToolMessage) else str(result)
        rec.update(state="done", content=content, status=getattr(result, "status", "success"),
                   result=digest(content), prev=head.value["hash"] if head else "genesis")
        rec["hash"] = digest({k: rec[k] for k in ("tool", "call_id", "proposed", "executed", "edited", "result", "prev")})
        return rec

    def _lock(self, ns):
        with self._guard:
            return self._locks.setdefault(ns, threading.Lock())

    def _alock(self, ns):
        with self._guard:
            return self._alocks.setdefault(ns, asyncio.Lock())

    def wrap_tool_call(self, request, handler):
        store = store_of(request)
        ns = self.namespace + (thread_id(request),)
        key = request.tool_call["id"]
        hit = store.get(ns, key)
        if hit is not None:
            return self._replay_or_conflict(hit, request.tool_call)
        rec = self._started(request)
        store.put(ns, key, rec)
        result = handler(request)
        with self._lock(ns):
            rec = self._done(rec, result, store.get(ns, HEAD))
            store.put(ns, key, rec)
            store.put(ns, HEAD, {"hash": rec["hash"], "call_id": key})
        return result

    async def awrap_tool_call(self, request, handler):
        store = store_of(request)
        ns = self.namespace + (thread_id(request),)
        key = request.tool_call["id"]
        hit = await store.aget(ns, key)
        if hit is not None:
            return self._replay_or_conflict(hit, request.tool_call)
        rec = self._started(request)
        await store.aput(ns, key, rec)
        result = await handler(request)
        async with self._alock(ns):
            rec = self._done(rec, result, await store.aget(ns, HEAD))
            await store.aput(ns, key, rec)
            await store.aput(ns, HEAD, {"hash": rec["hash"], "call_id": key})
        return result


def verify_chain(store, thread: str, namespace: tuple[str, ...] = NS) -> list[dict]:
    """Return the thread's receipts in chain order; raise if the chain is broken."""
    ns = namespace + (thread,)
    items = {i.key: i.value for i in store.search(ns, limit=10_000)}
    head = items.pop(HEAD, None)
    by_hash = {v["hash"]: v for v in items.values() if v.get("state") == "done"}
    chain, h = [], head["hash"] if head else "genesis"
    while h != "genesis":
        rec = by_hash.get(h)
        if rec is None:
            raise ValueError(f"receipt chain broken at {h[:12]}")
        expect = digest({k: rec[k] for k in ("tool", "call_id", "proposed", "executed", "edited", "result", "prev")})
        if expect != rec["hash"]:
            raise ValueError(f"receipt {rec['call_id']} was altered")
        chain.append(rec)
        h = rec["prev"]
    if len(chain) != len(by_hash):
        raise ValueError(f"{len(by_hash) - len(chain)} receipts are not on the chain")
    return list(reversed(chain))
