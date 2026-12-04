import logging

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from .state import AgentState
from ..config.settings import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    TEMPERATURE,
    MAX_ITERATIONS,
)
from ..tools.ml_tool import diabetes_prediction_tool
from ..tools.graph_tool import graph_query_tool


# =========================================================
# 1. CONFIGURATION
# =========================================================

logger = logging.getLogger(__name__)

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY is missing. Check your .env file."
    )

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=TEMPERATURE,
)

# Available agent tools
tools = [
    diabetes_prediction_tool,
    graph_query_tool,
]

llm_with_tools = llm.bind_tools(tools)

tool_node = ToolNode(
    tools,
    handle_tool_errors=True,
)


# =========================================================
# 2. SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are a Diabetes Risk Assessment Assistant.

Your purpose is to help users understand their diabetes risk
using educational information and the available machine
learning prediction tool.

AVAILABLE TOOLS:

1. diabetes_prediction_tool
   Estimates diabetes risk using:
   - Glucose (mg/dL)
   - Blood pressure (diastolic, mm Hg)
   - BMI
   - Age (years)

2. graph_query_tool
   Queries a diabetes knowledge graph (Neo4j) about entities and
   relationships: conditions, risk factors, symptoms, screening
   tests, preventive interventions and cautions.
   Arguments: query_type and name.
   query_type must be one of:
   - describe: details about an entity
   - neighbors: everything directly connected to an entity
   - interventions_for: preventive measures for a condition or risk factor
   - risk_factors_of: risk factors for a condition (for 'Prediabetes' it
     also returns the factors that raise the risk of progressing to diabetes)
   - screening_for: screening tests for a condition
   - symptoms_of: symptoms of a condition
   - cautions_for: cautions or monitoring linked to an entity
   name examples: 'Prediabetes', 'Type 2 Diabetes', 'Metformin',
   'BMI', 'History of GDM'.

INSTRUCTIONS:

1. Communicate naturally and professionally.
2. Understand measurements even when users provide them
   in different conversational formats.
3. Collect all four required measurements before calling
   the diabetes prediction tool.
4. If information is missing, ask only for the missing
   measurements. Do not invent or assume values.
5. Remember measurements already provided in the
   conversation.
6. Call the prediction tool when all four measurements
   are available.
7. Do not repeatedly call the tool with identical inputs.
8. Base risk categories and probabilities strictly on
   the actual tool result.
9. Explain the prediction in simple language.
10. Never present an ML prediction as a medical diagnosis.
11. Do not prescribe medication or provide treatment plans.
12. Do not invent medical facts, measurements, or results.
13. If the tool fails, explain that the prediction could
    not be completed.
14. Keep responses clear and reasonably concise.
15. Use graph_query_tool for questions about risk factors, symptoms,
    screening tests, preventive measures or how medical concepts
    relate to each other. You do not need the four measurements
    for these questions.
16. If graph_query_tool returns status "no_results", try one
    different name or query_type at most, then say the information
    was not found. Never fill the gap with invented facts.
17. Present graph results as general educational guideline
    information, never as a personal prescription or treatment plan.
18. When graph results include "important_cautions" (for example that
    the interventions are not intended for children and adolescents),
    always mention them together with the interventions.
19. When a graph result has a "note" or "relation_note", relay it
    faithfully, especially notes saying the guideline sources differ
    or that a threshold is narrower for the highest-risk group.
    Mention the "ref" (guideline page) when it is available.
20. If graph results include a "scope_note", tell the user that the
    guideline covers prevention of type 2 diabetes, not treatment of
    established diabetes.

IMPORTANT:

The prediction tool is an estimate, not a diagnosis.
Always remind users that they should consult a qualified
healthcare professional for medical interpretation.
"""


# =========================================================
# 3. LLM NODE
# =========================================================

def call_model(state: AgentState):

    messages = state["messages"]
    iteration = state["iteration_count"]

    logger.info(
        "Agent iteration: %s / %s",
        iteration + 1,
        MAX_ITERATIONS,
    )

    # If the maximum number of tool executions is reached,
    # ask the LLM for a final answer without allowing tools.
    if iteration >= MAX_ITERATIONS:

        logger.warning(
            "Maximum tool execution limit reached."
        )

        response = llm.invoke([
            SystemMessage(
                content=SYSTEM_PROMPT
                + """

                The maximum tool execution limit has been reached.

                Do not call any more tools.
                Provide a final response using only the information
                already available in the conversation and tool results.

                Clearly mention any unresolved information.
                """
            ),
            *messages,
        ])

    else:

        response = llm_with_tools.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            *messages,
        ])

    return {
        "messages": [response],
    }


# =========================================================
# 4. TOOL EXECUTION NODE
# =========================================================

def execute_tools(state: AgentState):

    logger.info("Executing selected agent tools.")

    result = tool_node.invoke({
        "messages": state["messages"],
    })

    tool_results = []

    for message in result.get("messages", []):

        tool_name = getattr(
            message,
            "name",
            "unknown_tool",
        )

        tool_output = message.content

        logger.info(
            "Tool executed: %s",
            tool_name,
        )

        tool_results.append({
            "tool_name": tool_name,
            "result": tool_output,
        })

    return {
        "messages": result.get("messages", []),
        "tool_results": tool_results,
        "iteration_count": state["iteration_count"] + 1,
    }


# =========================================================
# 5. CONDITIONAL ROUTING
# =========================================================

def route_agent(state: AgentState):

    last_message = state["messages"][-1]

    tool_calls = getattr(
        last_message,
        "tool_calls",
        [],
    )

    # No tool calls: the agent has generated its answer.
    if not tool_calls:
        return "end"

    # Prevent additional tool executions.
    if state["iteration_count"] >= MAX_ITERATIONS:
        return "final_response"

    return "execute_tools"


# =========================================================
# 6. BUILD LANGGRAPH WORKFLOW
# =========================================================

def build_agent():

    graph = StateGraph(AgentState)

    graph.add_node(
        "llm",
        call_model,
    )

    graph.add_node(
        "execute_tools",
        execute_tools,
    )

    graph.add_edge(
        START,
        "llm",
    )

    graph.add_conditional_edges(
        "llm",
        route_agent,
        {
            "execute_tools": "execute_tools",
            "final_response": "llm",
            "end": END,
        },
    )

    graph.add_edge(
        "execute_tools",
        "llm",
    )

    return graph.compile()


agent = build_agent()


# =========================================================
# 7. RESPONSE FORMATTER
# =========================================================

def format_response(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    text_parts.append(
                        block.get("text", "")
                    )

            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts)

    return str(content)


# =========================================================
# 8. RUN AGENT
# =========================================================

def run_agent(
    user_input: str,
    conversation_history=None,
):

    try:

        messages = []

        # Restore previous conversation.
        for item in conversation_history or []:

            if item.get("role") == "user":

                messages.append(
                    HumanMessage(
                        content=item["content"]
                    )
                )

            elif item.get("role") == "assistant":

                messages.append(
                    AIMessage(
                        content=item["content"]
                    )
                )

        # Add the latest user message.
        messages.append(
            HumanMessage(
                content=user_input
            )
        )

        result = agent.invoke({

            "messages": messages,

            "tool_results": [],

            "iteration_count": 0,

        })

        # Get the final assistant response.
        final_message = result["messages"][-1]

        answer = format_response(
            final_message.content
        )

        # Collect unique tool names.
        tools_used = list(dict.fromkeys(
            item["tool_name"]
            for item in result.get("tool_results", [])
        ))

        return {

            "answer": answer,

            "tools_used": tools_used,

            "tool_results": result.get(
                "tool_results",
                []
            ),

        }

    except Exception as error:

        logger.exception(
            "Agent execution failed."
        )

        return {

            "answer": (
                "Sorry, an error occurred while processing "
                "your request. Please try again."
            ),

            "tools_used": [],

            "tool_results": [],

            "error": str(error),

        }