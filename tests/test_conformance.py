"""Each documented HITL caveat, reproduced against the real langchain package and
then closed (or not) by this library. Assertions count real side effects."""
import jsonschema  # noqa: F401
import pytest
from langchain.agents.middleware import AgentMiddleware
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import ValidationError

from hitl_receipts import ApprovalReceipts, RawSchemaEditGuard, sticky_when, verify_chain
from .conftest import hitl

DELETE = {"name": "delete_rows", "args": {"table": "orders"}, "id": "call_del"}
EMAIL = {"name": "send_email", "args": {"to": "a@x.com", "body": "hi"}, "id": "call_mail"}
CFG = {"configurable": {"thread_id": "t"}}


def start(agent):
    return agent.invoke({"messages": [{"role": "user", "content": "go"}]}, CFG, version="v2")


# 1. "If it returns False on resume, the tool runs and the reviewer's answer is ignored, even a reject."
def flipping_predicate():
    state = {"gate": True}
    def when(req):
        return state["gate"]
    return state, when


def test_stock_reject_is_ignored_when_predicate_flips(agent_factory, world):
    flag, when = flipping_predicate()
    a = agent_factory([DELETE], [hitl(delete_rows={"allowed_decisions": ["approve", "reject"], "when": when})])
    r = start(a)
    flag["gate"] = False                      # a flag, policy lookup or clock changed while waiting
    a.invoke(Command(resume={r.interrupts[0].id: {"type": "reject", "message": "no"}}), CFG, version="v2")
    assert world.effects == [("delete_rows", "orders")]   # reproduced: the rejected delete ran


def test_sticky_when_keeps_the_reject(agent_factory, world):
    flag, when = flipping_predicate()
    a = agent_factory([DELETE], [hitl(delete_rows={"allowed_decisions": ["approve", "reject"],
                                                   "when": sticky_when(when)})])
    r = start(a)
    flag["gate"] = False
    a.invoke(Command(resume={r.interrupts[0].id: {"type": "reject", "message": "no"}}), CFG, version="v2")
    assert world.effects == []


# 2. "For a tool whose arguments are a raw JSON schema ... LangGraph does not check edits against them."
BAD_EDIT = {"type": "edit", "edited_action": {"name": "transfer", "args": {"amount": 5000, "to": "acct-9"}}}
TRANSFER = {"name": "transfer", "args": {"amount": 20, "to": "acct-1"}, "id": "call_tx"}


def test_stock_raw_schema_edit_is_not_checked(agent_factory, world):
    a = agent_factory([TRANSFER], [hitl(transfer=True)])
    r = start(a)
    a.invoke(Command(resume={r.interrupts[0].id: BAD_EDIT}), CFG, version="v2")
    assert world.effects == [("transfer", {"amount": 5000, "to": "acct-9"})]  # reproduced: maximum 100 ignored


def test_guard_blocks_raw_schema_edit(agent_factory, world):
    a = agent_factory([TRANSFER], [hitl(transfer=True), RawSchemaEditGuard()])
    r = start(a)
    out = a.invoke(Command(resume={r.interrupts[0].id: BAD_EDIT}), CFG, version="v2")
    assert world.effects == []
    assert "do not match transfer's schema" in str(out.value["messages"][-2].content)


# 3. "middleware listed before HumanInTheLoopMiddleware runs again up to the pause"
class CountsBeforeHandler(AgentMiddleware):
    def __init__(self, world):
        super().__init__()
        self.world = world

    def wrap_tool_call(self, request, handler):
        self.world.effects.append(("audit_log_write", request.tool_call["name"]))   # a side effect
        return handler(request)


def test_stock_side_effect_before_hitl_runs_twice(agent_factory, world):
    a = agent_factory([DELETE], [CountsBeforeHandler(world), hitl(delete_rows=True)])
    r = start(a)
    a.invoke(Command(resume={r.interrupts[0].id: {"type": "approve"}}), CFG, version="v2")
    assert world.effects.count(("audit_log_write", "delete_rows")) == 2    # reproduced
    assert world.effects.count(("delete_rows", "orders")) == 1


def test_same_middleware_after_hitl_runs_once(agent_factory, world):
    a = agent_factory([DELETE], [hitl(delete_rows=True), CountsBeforeHandler(world)])
    r = start(a)
    a.invoke(Command(resume={r.interrupts[0].id: {"type": "approve"}}), CFG, version="v2")
    assert world.effects.count(("audit_log_write", "delete_rows")) == 1


# 4. "Answering them again runs those tools twice." (batch with one invalid answer)
def test_reanswer_after_invalid_batch(agent_factory, world):
    """On langchain 1.6.0 I could NOT reproduce the double run with this script: the
    valid answer's tool ran once and its interrupt no longer showed as pending.
    Kept as a regression test; receipts make the outcome hold regardless."""
    store = InMemoryStore()
    a = agent_factory([EMAIL, DELETE], [hitl(send_email=True, delete_rows=True), ApprovalReceipts()], store)
    r = start(a)
    ids = {i.value["name"]: i.id for i in r.interrupts}
    bad = {"type": "edit", "edited_action": {"name": "delete_rows", "args": {}}}
    with pytest.raises(ValidationError):
        a.invoke(Command(resume={ids["send_email"]: {"type": "approve"}, ids["delete_rows"]: bad}), CFG, version="v2")
    a.invoke(Command(resume={ids["send_email"]: {"type": "approve"},
                             ids["delete_rows"]: {"type": "reject", "message": "no"}}), CFG, version="v2")
    assert world.effects.count(("send_email", "a@x.com")) == 1
    assert ("delete_rows", "orders") not in world.effects


# 5. Receipts: what was proposed vs what ran, chained.
def test_receipts_record_edits_and_verify(agent_factory, world):
    store = InMemoryStore()
    a = agent_factory([EMAIL, DELETE], [hitl(send_email=True, delete_rows=True), ApprovalReceipts()], store)
    r = start(a)
    ids = {i.value["name"]: i.id for i in r.interrupts}
    edit = {"type": "edit", "edited_action": {"name": "send_email", "args": {"to": "b@x.com", "body": "hi"}}}
    a.invoke(Command(resume={ids["send_email"]: edit, ids["delete_rows"]: {"type": "approve"}}), CFG, version="v2")
    chain = verify_chain(store, "t")
    by_tool = {c["tool"]: c for c in chain}
    assert by_tool["send_email"]["edited"] is True and by_tool["delete_rows"]["edited"] is False
    assert world.effects.count(("send_email", "b@x.com")) == 1

    # tamper with a receipt -> detected
    ns = ("hitl_receipts", "calls", "t")
    rec = store.get(ns, "call_mail").value
    rec["executed"] = "0" * 64
    store.put(ns, "call_mail", rec)
    with pytest.raises(ValueError, match="altered"):
        verify_chain(store, "t")
