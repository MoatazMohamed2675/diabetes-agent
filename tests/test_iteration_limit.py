import sys
import importlib
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def test_agent_stops_after_five_tool_rounds(monkeypatch):
    # Import the actual agent module
    agent_module = importlib.import_module(
        "diabetes_agent.agent.agent"
    )

    monkeypatch.setattr(agent_module, "MAX_ITERATIONS", 5)

    counters = {
        "model_calls": 0,
        "tool_rounds": 0,
        "final_calls": 0,
    }

    # Mock LLM: always requests another tool
    class FakeLLM:
        def invoke(self, messages):
            counters["model_calls"] += 1

            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "mock_tool",
                        "args": {},
                        "id": f"call_{counters['model_calls']}",
                        "type": "tool_call",
                    }
                ],
            )

    # Mock tool execution: increments the iteration counter
    def fake_execute_tools(state):
        counters["tool_rounds"] += 1

        last_message = state["messages"][-1]
        tool_call_id = last_message.tool_calls[0]["id"]

        return {
            "messages": [
                ToolMessage(
                    content="Mock tool result",
                    tool_call_id=tool_call_id,
                )
            ],
            "tool_results": [],
            "iteration_count": state.get("iteration_count", 0) + 1,
        }

    # Mock final response
    def fake_final_response(state):
        counters["final_calls"] += 1

        return {
            "messages": [
                AIMessage(
                    content="Maximum iteration limit reached."
                )
            ]
        }

    monkeypatch.setattr(
        agent_module, "llm_with_tools", FakeLLM()
    )
    monkeypatch.setattr(
        agent_module, "execute_tools", fake_execute_tools
    )
    monkeypatch.setattr(
        agent_module, "final_response", fake_final_response
    )

    # Build and execute the real LangGraph workflow
    app = agent_module.build_agent()

    result = app.invoke({
        "messages": [
            HumanMessage(content="Run the test.")
        ],
        "tool_results": [],
        "iteration_count": 0,
    })

    # Verify the maximum iteration behavior
    assert counters["tool_rounds"] == 5
    assert counters["model_calls"] == 6
    assert counters["final_calls"] == 1
    assert result["iteration_count"] == 5

    print("\n========== ITERATION LIMIT TEST ==========")
    print("Tool execution rounds:", counters["tool_rounds"])
    print("Model calls:", counters["model_calls"])
    print("Final response calls:", counters["final_calls"])
    print("Final iteration count:", result["iteration_count"])
    print("Result: MAXIMUM ITERATION LIMIT WORKS")
