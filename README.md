# hitl-receipts

Approval receipts and guards for LangChain's `HumanInTheLoopMiddleware`, plus a conformance suite that reproduces each documented caveat against the real package and counts side effects.

![demo](demo/demo.gif)

The [human-in-the-loop docs](https://docs.langchain.com/oss/python/langchain/human-in-the-loop) are honest about what is still left to the developer. This repo turns each caveat into a test that runs against the installed `langchain`, then closes it where a small middleware can.

| Documented caveat | Reproduced on langchain 1.4.6, 1.5.3 and 1.6.0? | Fix here |
|---|---|---|
| "If it returns False on resume, the tool runs and the reviewer's answer is ignored, even a reject." | **Yes**: the rejected `delete_rows` ran | `sticky_when(pred)` stores the predicate's first answer per tool call in the LangGraph store |
| Raw-JSON-schema tools (MCP): "LangGraph does not check edits against them." | **Yes**: an edit to `amount=5000` ran past `maximum: 100` | `RawSchemaEditGuard` validates with `jsonschema` before the tool runs |
| "middleware listed before HumanInTheLoopMiddleware runs again up to the pause" | **Yes**: a side effect before the handler ran twice | Ordering (test shows the difference) |
| "Answering them again runs those tools twice." | **No**, not with my script: the valid answer's tool ran once | `ApprovalReceipts` makes it hold regardless: a tool call never runs twice |

## ApprovalReceipts

List it **last** in `middleware=[...]` so it wraps only the tool itself. For every call that reaches the tool, it writes a receipt to the LangGraph store before the tool runs:

- digests of the arguments the model **proposed** and the arguments that **executed**, and whether a reviewer **edited** them (the three questions in [this forum thread](https://forum.langchain.com/t/does-hitl-approval-actually-bind-the-action-that-reaches-the-executor/4517));
- a digest of the result, and a per-thread **hash chain** (`verify_chain` detects altered or missing receipts);
- **one-shot execution**: a replayed call returns the recorded result; a call that started but never finished raises `ReceiptConflict`, because the tool may already have acted and a human should decide.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.store.memory import InMemoryStore
from hitl_receipts import ApprovalReceipts, RawSchemaEditGuard, sticky_when

agent = create_agent(
    model=..., tools=[...], checkpointer=..., store=InMemoryStore(),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={"execute_sql": {"allowed_decisions": ["approve", "reject"],
                                          "when": sticky_when(is_write_query)}},
            interrupt_mode="per_call"),
        RawSchemaEditGuard(),
        ApprovalReceipts(),          # last: wraps only the tool
    ])
```

## Run it

```
pip install -e ".[dev]"
pytest -q                                          # 15 tests (sync and async), real langchain + langgraph, scripted fake model
python demo/run_demo.py                            # stock vs fixed, side by side
bash scripts/version_matrix.sh 1.4.6 1.5.3 1.6.0   # the conformance tests against each release, fresh venv each
```

CI runs the suite against langchain 1.4.6, 1.5.3 and 1.6.0. Captured output from my runs is in [`results/`](results/): the same three caveats reproduce on all three releases, and the fourth reproduces on none.

## Limits

- Sync and async hooks are both covered. Parallel tool calls from one model turn are linked into the chain in completion order under a per-thread lock; that lock is per process, so several workers sharing one store would need the store's own compare-and-set.
- Receipts live in the LangGraph store; with `InMemoryStore` they die with the process. Use a persistent store in production.
- Tested with a scripted fake model, not a live LLM.

## Why I built this

I've built approval gates in LangGraph before: [Pro2Pro](https://github.com/dilipna) puts a human approval gate in front of a checkpointed LangGraph agent's MCP tools, and [AxonFDE](https://github.com/dilipna/axon-fde) uses approval-gated actions with a hash-chained audit log (0 unauthorized actions in 50 role-by-action cells).

Dilip Nallamasa · github.com/dilipna
