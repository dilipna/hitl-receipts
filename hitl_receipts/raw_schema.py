"""RawSchemaEditGuard: validate arguments of raw-JSON-schema tools before they run.

The HITL docs: "For a tool whose arguments are a raw JSON schema instead of a
Pydantic model, response_schema shows the arguments, but LangGraph does not
check edits against them." MCP tools are the common case. List this middleware
after HumanInTheLoopMiddleware so it sees the reviewer's edited arguments.
"""
from __future__ import annotations

import jsonschema
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage


class RawSchemaEditGuard(AgentMiddleware):
    @staticmethod
    def _blocked(request):
        tool = request.tool
        schema = getattr(tool, "args_schema", None) if tool is not None else None
        if isinstance(schema, dict):
            try:
                jsonschema.validate(request.tool_call["args"], schema)
            except jsonschema.ValidationError as e:
                return ToolMessage(content=f"Blocked: arguments do not match {tool.name}'s schema: {e.message}",
                                   tool_call_id=request.tool_call["id"], name=tool.name, status="error")
        return None

    def wrap_tool_call(self, request, handler):
        return self._blocked(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._blocked(request) or await handler(request)
