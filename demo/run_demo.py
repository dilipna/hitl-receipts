"""Reproduce each documented HumanInTheLoopMiddleware caveat against the installed
langchain, with and without hitl_receipts. Prints the real side effects."""
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langgraph.store.memory import InMemoryStore  # noqa: E402
from langgraph.types import Command  # noqa: E402

from hitl_receipts import ApprovalReceipts, RawSchemaEditGuard, sticky_when, verify_chain  # noqa: E402
from tests.conftest import World, hitl, make_agent  # noqa: E402
from tests.test_conformance import (BAD_EDIT, CFG, DELETE, EMAIL, TRANSFER, CountsBeforeHandler,  # noqa: E402
                                    flipping_predicate, start)


def build_tools(world):
    from langchain.tools import tool
    from langchain_core.tools import StructuredTool

    @tool
    def send_email(to: str, body: str) -> str:
        """Send an email."""
        world.effects.append(("send_email", to)); return "sent"

    @tool
    def delete_rows(table: str) -> str:
        """Delete rows."""
        world.effects.append(("delete_rows", table)); return "deleted"

    def _t(**kw):
        world.effects.append(("transfer", kw)); return "ok"
    transfer = StructuredTool.from_function(func=_t, name="transfer", description="Move money.", args_schema={
        "type": "object", "properties": {"amount": {"type": "number", "maximum": 100}, "to": {"type": "string"}},
        "required": ["amount", "to"], "additionalProperties": False})
    return {"send_email": send_email, "delete_rows": delete_rows, "transfer": transfer}


def reject_after_flip(guarded):
    w = World(); flag, when = flipping_predicate()
    when = sticky_when(when) if guarded else when
    a = make_agent(build_tools(w), [DELETE], [hitl(delete_rows={"allowed_decisions": ["approve", "reject"], "when": when})])
    r = start(a); flag["gate"] = False
    a.invoke(Command(resume={r.interrupts[0].id: {"type": "reject", "message": "no"}}), CFG, version="v2")
    return w.effects


def raw_schema_edit(guarded):
    w = World()
    mw = [hitl(transfer=True)] + ([RawSchemaEditGuard()] if guarded else [])
    a = make_agent(build_tools(w), [TRANSFER], mw)
    r = start(a)
    a.invoke(Command(resume={r.interrupts[0].id: BAD_EDIT}), CFG, version="v2")
    return w.effects


def side_effect_before_hitl(guarded):
    w = World()
    mw = [hitl(delete_rows=True), CountsBeforeHandler(w)] if guarded else [CountsBeforeHandler(w), hitl(delete_rows=True)]
    a = make_agent(build_tools(w), [DELETE], mw)
    r = start(a)
    a.invoke(Command(resume={r.interrupts[0].id: {"type": "approve"}}), CFG, version="v2")
    return w.effects


def show(effects):
    return ", ".join(f"{e[0]}({list(e[1].values())[0] if isinstance(e[1], dict) else e[1]})" for e in effects) or "nothing ran"


if __name__ == "__main__":
    print(f"langchain {version('langchain')}, langgraph {version('langgraph')}: real HumanInTheLoopMiddleware, per_call mode\n")
    cases = [("reviewer REJECTS delete; `when` flips on resume", reject_after_flip, "sticky_when"),
             ("reviewer edits MCP-style tool to amount=5000 (max 100)", raw_schema_edit, "RawSchemaEditGuard"),
             ("audit-log middleware listed before HITL", side_effect_before_hitl, "listed after HITL")]
    for title, fn, fix in cases:
        print(f"* {title}")
        print(f"    stock : {show(fn(False))}")
        print(f"    fixed : {show(fn(True))}   [{fix}]")
    w = World(); store = InMemoryStore()
    a = make_agent(build_tools(w), [EMAIL, DELETE], [hitl(send_email=True, delete_rows=True), ApprovalReceipts()], store)
    r = start(a); ids = {i.value["name"]: i.id for i in r.interrupts}
    a.invoke(Command(resume={ids["send_email"]: {"type": "edit", "edited_action": {"name": "send_email",
             "args": {"to": "b@x.com", "body": "hi"}}}, ids["delete_rows"]: {"type": "approve"}}), CFG, version="v2")
    print("\n* receipts after one edited and one approved call (hash-chained, verified):")
    for rec in verify_chain(store, "t"):
        print(f"    {rec['tool']:<11} edited={str(rec['edited']):<5} proposed={rec['proposed'][:8]} "
              f"executed={rec['executed'][:8]} hash={rec['hash'][:8]}")
