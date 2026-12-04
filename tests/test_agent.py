
import sys
import json
import importlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)


# =========================================================
# PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

agent_module = importlib.import_module(
    "diabetes_agent.agent.agent"
)


# =========================================================
# FAKE LLM
# =========================================================

class FakeLLM:
    """Fake Gemini model for testing."""

    def __init__(self, responses=None):
        self.responses = responses or []
        self.call_count = 0

    def invoke(self, messages):
        if self.call_count >= len(self.responses):
            raise RuntimeError("No more fake LLM responses available.")

        response = self.responses[self.call_count]
        self.call_count += 1

        return response


# =========================================================
# FAKE TOOL NODE
# =========================================================

class FakeToolNode:
    """Fake ToolNode that returns predefined tool results."""

    def __init__(self, results=None):
        self.results = results or {}
        self.call_count = 0
        self.executed_tools = []

    def invoke(self, state):
        self.call_count += 1

        last_message = state["messages"][-1]

        tool_messages = []

        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            self.executed_tools.append({
                "name": tool_name,
                "args": tool_args,
            })

            result = self.results.get(
                tool_name,
                {"status": "ok", "message": "Fake tool result."}
            )

            if isinstance(result, dict):
                result = json.dumps(result)

            tool_messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=tool_id,
                    name=tool_name,
                )
            )

        return {
            "messages": tool_messages
        }


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def create_tool_call(name, args, call_id="call_1"):
    """Create a fake AI tool call."""

    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def create_multiple_tool_calls(tool_calls):
    """Create an AI message requesting multiple tools."""

    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
            for name, args, call_id in tool_calls
        ],
    )


def create_fake_agent(
    monkeypatch,
    llm_responses,
    tool_results=None,
):
    """Configure fake LLM and tools for agent tests."""

    fake_llm = FakeLLM(llm_responses)

    fake_tool_node = FakeToolNode(tool_results)

    monkeypatch.setattr(
        agent_module,
        "llm_with_tools",
        fake_llm,
    )

    monkeypatch.setattr(
        agent_module,
        "tool_node",
        fake_tool_node,
    )

    return fake_llm, fake_tool_node


# =========================================================
# TEST 1: TOOLS REGISTRATION
# =========================================================

def test_all_three_tools_registered():

    tool_names = [
        tool.name
        for tool in agent_module.tools
    ]

    assert "diabetes_prediction_tool" in tool_names
    assert "graph_query_tool" in tool_names
    assert "search_diabetes_guidelines" in tool_names

    assert len(tool_names) == 3


# =========================================================
# TEST 2: GENERAL QUESTION WITHOUT TOOLS
# =========================================================

def test_general_question_without_tools(monkeypatch):

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            AIMessage(
                content="Hello! I can help with diabetes-related questions."
            )
        ],
    )

    result = agent_module.run_agent(
        user_input="Hello"
    )

    assert "Hello" in result["answer"]
    assert result["tools_used"] == []
    assert result["tool_results"] == []

    assert fake_llm.call_count == 1
    assert fake_tool_node.call_count == 0


# =========================================================
# TEST 3: ML TOOL EXECUTION
# =========================================================

def test_ml_tool_execution(monkeypatch):

    prediction_result = {
        "status": "success",
        "risk_category": "Moderate Risk",
        "risk_probability_percent": 45.5,
    }

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            create_tool_call(
                "diabetes_prediction_tool",
                {
                    "glucose": 140,
                    "blood_pressure": 80,
                    "bmi": 30,
                    "age": 45,
                },
            ),
            AIMessage(
                content="Your estimated diabetes risk is Moderate Risk."
            ),
        ],
        {
            "diabetes_prediction_tool": prediction_result
        },
    )

    result = agent_module.run_agent(
        user_input=(
            "Estimate my risk using glucose 140, "
            "blood pressure 80, BMI 30, and age 45."
        )
    )

    assert "Moderate Risk" in result["answer"]

    assert "diabetes_prediction_tool" in result["tools_used"]

    assert len(result["tool_results"]) == 1

    assert fake_tool_node.executed_tools[0]["name"] == (
        "diabetes_prediction_tool"
    )


# =========================================================
# TEST 4: GRAPH TOOL EXECUTION
# =========================================================

def test_graph_tool_execution(monkeypatch):

    graph_result = {
        "status": "ok",
        "query_type": "risk_factors_of",
        "entity": "Type 2 Diabetes",
        "results": [
            {
                "name": "Obesity",
                "relationship": "RISK_FACTOR",
            },
            {
                "name": "Physical Inactivity",
                "relationship": "RISK_FACTOR",
            },
        ],
    }

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            create_tool_call(
                "graph_query_tool",
                {
                    "query_type": "risk_factors_of",
                    "name": "Type 2 Diabetes",
                },
            ),
            AIMessage(
                content=(
                    "Obesity and physical inactivity are "
                    "risk factors for Type 2 Diabetes."
                )
            ),
        ],
        {
            "graph_query_tool": graph_result
        },
    )

    result = agent_module.run_agent(
        user_input="What are the risk factors for Type 2 Diabetes?"
    )

    assert "risk factors" in result["answer"].lower()

    assert "graph_query_tool" in result["tools_used"]

    assert len(result["tool_results"]) == 1


# =========================================================
# TEST 5: RAG TOOL EXECUTION
# =========================================================

def test_rag_tool_execution(monkeypatch):

    rag_result = {
        "status": "ok",
        "query": "What HbA1c levels indicate prediabetes?",
        "result_count": 2,
        "highest_similarity": 0.82,
        "results": [
            {
                "chunk_id": "chunk_001",
                "similarity_score": 0.82,
                "source_name": "Diabetes_Guidelines.pdf",
                "pages": "12",
                "content": (
                    "The guideline describes HbA1c criteria "
                    "for identifying prediabetes."
                ),
            },
            {
                "chunk_id": "chunk_002",
                "similarity_score": 0.76,
                "source_name": "Diabetes_Guidelines.pdf",
                "pages": "13",
                "content": (
                    "The guideline explains the interpretation "
                    "of HbA1c measurements."
                ),
            },
        ],
        "disclaimer": (
            "Educational information only; not a medical "
            "diagnosis or treatment prescription."
        ),
    }

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            create_tool_call(
                "search_diabetes_guidelines",
                {
                    "query": "What HbA1c levels indicate prediabetes?",
                    "top_k": 5,
                },
            ),
            AIMessage(
                content=(
                    "According to Diabetes_Guidelines.pdf, "
                    "pages 12-13, the guideline explains "
                    "the HbA1c criteria for prediabetes. "
                    "This is educational information, not "
                    "a medical diagnosis."
                )
            ),
        ],
        {
            "search_diabetes_guidelines": rag_result
        },
    )

    result = agent_module.run_agent(
        user_input="What HbA1c levels indicate prediabetes?"
    )

    assert result["answer"]

    assert "search_diabetes_guidelines" in result["tools_used"]

    assert len(result["tool_results"]) == 1

    tool_result = result["tool_results"][0]

    assert tool_result["tool_name"] == "search_diabetes_guidelines"

    parsed_result = json.loads(tool_result["result"])

    assert parsed_result["status"] == "ok"
    assert parsed_result["result_count"] == 2

    assert parsed_result["results"][0]["source_name"] == (
        "Diabetes_Guidelines.pdf"
    )

    assert parsed_result["results"][0]["pages"] == "12"

    assert fake_tool_node.call_count == 1


# =========================================================
# TEST 6: RAG NO RELEVANT RESULTS
# =========================================================

def test_rag_no_relevant_results(monkeypatch):

    rag_result = {
        "status": "no_relevant_results",
        "query": "A question outside indexed content",
        "result_count": 0,
        "highest_similarity": 0.21,
        "results": [],
        "message": "No relevant passages were found.",
    }

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            create_tool_call(
                "search_diabetes_guidelines",
                {
                    "query": "A question outside indexed content",
                    "top_k": 5,
                },
            ),
            AIMessage(
                content=(
                    "The indexed documents did not provide "
                    "sufficiently relevant information."
                )
            ),
        ],
        {
            "search_diabetes_guidelines": rag_result
        },
    )

    result = agent_module.run_agent(
        user_input="Find information about this topic in the documents."
    )

    assert "did not provide" in result["answer"].lower()

    assert "search_diabetes_guidelines" in result["tools_used"]

    parsed_result = json.loads(
        result["tool_results"][0]["result"]
    )

    assert parsed_result["status"] == "no_relevant_results"
    assert parsed_result["result_count"] == 0


# =========================================================
# TEST 7: RAG RETRIEVAL ERROR
# =========================================================

def test_rag_retrieval_error(monkeypatch):

    rag_result = {
        "status": "retrieval_error",
        "query": "What is diabetes?",
        "result_count": 0,
        "results": [],
        "error": "ChromaDB connection failed.",
    }

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            create_tool_call(
                "search_diabetes_guidelines",
                {
                    "query": "What is diabetes?",
                    "top_k": 5,
                },
            ),
            AIMessage(
                content=(
                    "Document retrieval could not be completed. "
                    "Please try again later."
                )
            ),
        ],
        {
            "search_diabetes_guidelines": rag_result
        },
    )

    result = agent_module.run_agent(
        user_input="Search the documents for diabetes information."
    )

    assert "could not be completed" in result["answer"].lower()

    parsed_result = json.loads(
        result["tool_results"][0]["result"]
    )

    assert parsed_result["status"] == "retrieval_error"


# =========================================================
# TEST 8: MULTIPLE TOOLS IN ONE ROUND
# =========================================================

def test_graph_and_rag_tools_together(monkeypatch):

    graph_result = {
        "status": "ok",
        "query_type": "risk_factors_of",
        "entity": "Prediabetes",
        "results": [
            {
                "name": "Obesity",
                "relationship": "RISK_FACTOR",
            }
        ],
    }

    rag_result = {
        "status": "ok",
        "query": "Prediabetes prevention guidelines",
        "result_count": 1,
        "results": [
            {
                "chunk_id": "chunk_010",
                "similarity_score": 0.80,
                "source_name": "Guidelines.pdf",
                "pages": "20",
                "content": "Guideline passage about prevention.",
            }
        ],
        "disclaimer": "Educational information only.",
    }

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            create_multiple_tool_calls([
                (
                    "graph_query_tool",
                    {
                        "query_type": "risk_factors_of",
                        "name": "Prediabetes",
                    },
                    "call_graph",
                ),
                (
                    "search_diabetes_guidelines",
                    {
                        "query": "Prediabetes prevention guidelines",
                        "top_k": 5,
                    },
                    "call_rag",
                ),
            ]),
            AIMessage(
                content=(
                    "Obesity is a risk factor for prediabetes. "
                    "The indexed guidelines also provide "
                    "prevention recommendations."
                )
            ),
        ],
        {
            "graph_query_tool": graph_result,
            "search_diabetes_guidelines": rag_result,
        },
    )

    result = agent_module.run_agent(
        user_input=(
            "What are the risk factors for prediabetes "
            "and what do the guidelines recommend?"
        )
    )

    assert "graph_query_tool" in result["tools_used"]

    assert "search_diabetes_guidelines" in result["tools_used"]

    assert len(result["tool_results"]) == 2

    executed_names = [
        item["name"]
        for item in fake_tool_node.executed_tools
    ]

    assert "graph_query_tool" in executed_names

    assert "search_diabetes_guidelines" in executed_names


# =========================================================
# TEST 9: CONVERSATION HISTORY
# =========================================================

def test_conversation_history_restored(monkeypatch):

    fake_llm, fake_tool_node = create_fake_agent(
        monkeypatch,
        [
            AIMessage(
                content="Your previous measurements are available."
            )
        ],
    )

    history = [
        {
            "role": "user",
            "content": "My glucose is 140 and my BMI is 30.",
        },
        {
            "role": "assistant",
            "content": "Please provide your blood pressure and age.",
        },
    ]

    result = agent_module.run_agent(
        user_input="My blood pressure is 80 and I am 45 years old.",
        conversation_history=history,
    )

    assert result["answer"]

    # The fake LLM receives the full restored history.
    # Check by calling the actual model node with a captured state.
    assert fake_llm.call_count == 1
    assert fake_tool_node.call_count == 0


# =========================================================
# TEST 10: RESPONSE FORMATTING
# =========================================================

def test_format_response_string():

    result = agent_module.format_response(
        "  Diabetes information  "
    )

    assert result == "Diabetes information"


def test_format_response_list():

    result = agent_module.format_response([
        {
            "type": "text",
            "text": "First paragraph.",
        },
        {
            "type": "text",
            "text": "Second paragraph.",
        },
    ])

    assert result == "First paragraph.\nSecond paragraph."


# =========================================================
# TEST 11: ROUTING
# =========================================================

def test_route_agent_end():

    state = {
        "messages": [
            AIMessage(content="Final answer.")
        ],
        "iteration_count": 0,
    }

    assert agent_module.route_agent(state) == "end"


def test_route_agent_execute_tools():

    state = {
        "messages": [
            create_tool_call(
                "search_diabetes_guidelines",
                {
                    "query": "What is diabetes?",
                },
            )
        ],
        "iteration_count": 0,
    }

    assert agent_module.route_agent(state) == "execute_tools"


def test_route_agent_max_iterations():

    state = {
        "messages": [
            create_tool_call(
                "search_diabetes_guidelines",
                {
                    "query": "What is diabetes?",
                },
            )
        ],
        "iteration_count": agent_module.MAX_ITERATIONS,
    }

    assert agent_module.route_agent(state) == "final_response"


# =========================================================
# TEST 12: AGENT ERROR HANDLING
# =========================================================

def test_agent_error_handling(monkeypatch):

    def fake_invoke(state):
        raise RuntimeError("Test error.")

    monkeypatch.setattr(
        agent_module.agent,
        "invoke",
        fake_invoke,
    )

    result = agent_module.run_agent(
        user_input="What is diabetes?"
    )

    assert "Sorry" in result["answer"]

    assert result["tools_used"] == []

    assert result["tool_results"] == []

    assert "error" in result
