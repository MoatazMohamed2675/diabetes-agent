from typing import Annotated, Any, TypedDict
import operator

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):

    # Conversation history
    messages: Annotated[list[AnyMessage], add_messages]

    # Structured results returned by tools
    tool_results: Annotated[list[dict[str, Any]], operator.add]

    # Number of individual agent actions
    # Tool call = 1, asking user = 1, final response = 1
    iteration_count: int
    request_completed: bool