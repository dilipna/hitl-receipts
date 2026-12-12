import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore


class FakeModel(GenericFakeChatModel):
    """Scripted model: first turn proposes tool calls, then says done."""
    def bind_tools(self, tools, **kw):
        return self


class World:
    """Counts real side effects. Every assertion in this suite is about this list."""
    def __init__(self):
        self.effects = []


@pytest.fixture
def world():
    return World()


@pytest.fixture
def tools(world):
    @tool
    def send_email(to: str, body: str) -> str:
        """Send an email."""
        world.effects.append(("send_email", to))
        return f"sent to {to}"

    @tool
    def delete_rows(table: str) -> str:
        """Delete rows from a table."""
        world.effects.append(("delete_rows", table))
        return f"deleted from {table}"

    def _transfer(**kw):
        world.effects.append(("transfer", kw))
        return f"transferred {kw}"

    # An MCP-style tool: its arguments are a raw JSON schema, not a Pydantic model.
    transfer = StructuredTool.from_function(
        func=_transfer, name="transfer", description="Move money between accounts.",
        args_schema={"type": "object",
                     "properties": {"amount": {"type": "number", "maximum": 100}, "to": {"type": "string"}},
                     "required": ["amount", "to"], "additionalProperties": False})
    return {"send_email": send_email, "delete_rows": delete_rows, "transfer": transfer}


def make_agent(tools, calls, middleware, store=None):
    model = FakeModel(messages=iter([AIMessage(content="", tool_calls=calls)] +
                                    [AIMessage(content="done")] * 5))
    return create_agent(model=model, tools=list(tools.values()), middleware=middleware,
                        checkpointer=InMemorySaver(), store=store or InMemoryStore())


@pytest.fixture
def agent_factory(tools):
    return lambda calls, middleware, store=None: make_agent(tools, calls, middleware, store)


def hitl(**interrupt_on):
    return HumanInTheLoopMiddleware(interrupt_on=interrupt_on, interrupt_mode="per_call")
