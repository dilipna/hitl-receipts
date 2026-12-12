"""The same guarantees on the async path (agent.ainvoke, awrap_tool_call)."""
import asyncio

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from hitl_receipts import ApprovalReceipts, RawSchemaEditGuard, sticky_when, verify_chain
from .conftest import hitl

DELETE = {"name": "delete_rows", "args": {"table": "orders"}, "id": "call_del"}
EMAIL = {"name": "send_email", "args": {"to": "a@x.com", "body": "hi"}, "id": "call_mail"}
PAY = {"name": "transfer", "args": {"amount": 50, "to": "acct_1"}, "id": "call_pay"}
CFG = {"configurable": {"thread_id": "t"}}


def run(coro):
    return asyncio.run(coro)


async def start(agent):
    return await agent.ainvoke({"messages": [{"role": "user", "content": "go"}]}, CFG, version="v2")


def test_async_receipts_edit_and_chain(agent_factory, world):
    store = InMemoryStore()
    a = agent_factory([EMAIL, DELETE], [hitl(send_email=True, delete_rows=True), ApprovalReceipts()], store)

    async def go():
        r = await start(a)
        ids = {i.value["name"]: i.id for i in r.interrupts}
        edit = {"type": "edit", "edited_action": {"name": "send_email", "args": {"to": "b@x.com", "body": "hi"}}}
        await a.ainvoke(Command(resume={ids["send_email"]: edit, ids["delete_rows"]: {"type": "approve"}}),
                        CFG, version="v2")
    run(go())
    by_tool = {c["tool"]: c for c in verify_chain(store, "t")}
    assert by_tool["send_email"]["edited"] is True and by_tool["delete_rows"]["edited"] is False
    assert world.effects.count(("send_email", "b@x.com")) == 1


def test_async_sticky_when_keeps_reject(agent_factory, world):
    flag = {"gate": True}
    when = sticky_when(lambda req: flag["gate"])
    a = agent_factory([DELETE], [hitl(delete_rows={"allowed_decisions": ["approve", "reject"], "when": when})])

    async def go():
        r = await start(a)
        flag["gate"] = False
        await a.ainvoke(Command(resume={r.interrupts[0].id: {"type": "reject", "message": "no"}}), CFG, version="v2")
    run(go())
    assert ("delete_rows", "orders") not in world.effects


def test_async_raw_schema_guard(agent_factory, world):
    a = agent_factory([PAY], [hitl(transfer=True), RawSchemaEditGuard()])

    async def go():
        r = await start(a)
        edit = {"type": "edit", "edited_action": {"name": "transfer", "args": {"amount": 5000, "to": "acct_1"}}}
        await a.ainvoke(Command(resume={r.interrupts[0].id: edit}), CFG, version="v2")
    run(go())
    assert not any(e[0] == "transfer" for e in world.effects)


def test_parallel_calls_keep_one_chain(agent_factory, world):
    """Five tool calls in one AIMessage run concurrently; the chain must not fork."""
    store = InMemoryStore()
    calls = [{"name": "send_email", "args": {"to": f"u{i}@x.com", "body": "hi"}, "id": f"call_{i}"} for i in range(5)]
    a = agent_factory(calls, [ApprovalReceipts()], store)
    run(start(a))
    assert len(verify_chain(store, "t")) == 5
    assert len(world.effects) == 5
