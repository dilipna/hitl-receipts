from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from hitl_receipts import ApprovalReceipts, ReceiptConflict


def request(store, call_id="c1", args=None):
    call = {"name": "pay", "args": args or {"amount": 5}, "id": call_id}
    state = {"messages": [AIMessage(content="", tool_calls=[{**call, "args": {"amount": 5}}])]}
    return SimpleNamespace(tool_call=call, tool=None, state=state,
                           runtime=SimpleNamespace(store=store, config={"configurable": {"thread_id": "t"}}))


def test_same_call_never_runs_twice():
    store, runs = InMemoryStore(), []
    def handler(req):
        runs.append(1)
        return ToolMessage(content="paid", tool_call_id=req.tool_call["id"])
    mw = ApprovalReceipts()
    first = mw.wrap_tool_call(request(store), handler)
    again = mw.wrap_tool_call(request(store), handler)        # replay / re-answer / retry
    assert runs == [1] and first.content == again.content == "paid"


def test_crash_mid_call_needs_a_human():
    store = InMemoryStore()
    def boom(req):
        raise SystemExit("process died")
    mw = ApprovalReceipts()
    with pytest.raises(SystemExit):
        mw.wrap_tool_call(request(store), boom)
    with pytest.raises(ReceiptConflict):
        mw.wrap_tool_call(request(store), lambda r: ToolMessage(content="x", tool_call_id="c1"))


def test_missing_store_is_a_clear_error():
    req = request(InMemoryStore())
    req.runtime.store = None
    with pytest.raises(RuntimeError, match="needs a LangGraph store"):
        ApprovalReceipts().wrap_tool_call(req, lambda r: None)
