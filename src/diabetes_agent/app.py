# =========================================================



import sys
import json
import logging
from pathlib import Path

import streamlit as st

# =========================================================
# PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# =========================================================
# IMPORT PROJECT MODULES
# =========================================================

from diabetes_agent.config.settings import MAX_ITERATIONS
from diabetes_agent.agent.agent import run_agent


# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Diabetes Risk Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #ffffff;
    }

    .main .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .app-title {
        font-size: 32px;
        font-weight: 750;
        color: #172033;
        margin-bottom: 4px;
    }

    .app-subtitle {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 25px;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    [data-testid="stSidebar"] * {
        color: #ffffff;
    }

    [data-testid="stSidebar"] .stMarkdown p {
        color: #d1d5db;
    }

    [data-testid="stSidebar"] hr {
        border-color: #374151;
    }

    [data-testid="stSidebar"] button {
        background-color: #16a34a;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }

    [data-testid="stSidebar"] button:hover {
        background-color: #15803d;
        color: white;
    }

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 15px;
        margin-bottom: 14px;
    }

    [data-testid="stChatMessage"]:has(
        [data-testid="chatAvatarIcon-user"]
    ) {
        background-color: #e8f5e9;
    }

    [data-testid="stChatMessage"]:has(
        [data-testid="chatAvatarIcon-assistant"]
    ) {
        background-color: #f3f4f6;
    }

    [data-testid="stChatInput"] {
        background-color: #ffffff;
    }

    [data-testid="stChatInput"] textarea {
        background-color: #ffffff;
        color: #172033;
        border-radius: 12px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    [data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 14px;
    }

    [data-testid="stExpander"] {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
    }

    .risk-title {
        color: #64748b;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.7px;
        margin-bottom: 5px;
    }

    .risk-value {
        color: #172033;
        font-size: 25px;
        font-weight: 750;
        margin-bottom: 15px;
    }

    .section-heading {
        color: #172033;
        font-size: 19px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 10px;
    }

    .rag-source {
        color: #475569;
        font-size: 13px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 I'm your Diabetes Risk Assessment "
                "Assistant.\n\n"
                "I can help you understand diabetes risk, "
                "explore medical guidelines, and answer "
                "questions using our diabetes knowledge base.\n\n"
                "You can ask me about diabetes, or provide "
                "your glucose, blood pressure, BMI, and age "
                "to estimate your diabetes risk."
            ),
            "tools_used": [],
            "tool_results": [],
        }
    ]

if "iteration_count" not in st.session_state:
    st.session_state.iteration_count = 0


# =========================================================
# HELPER: PARSE TOOL RESULTS
# =========================================================

def parse_tool_result(raw_result):
    """Convert a tool result from JSON string to dictionary."""

    if isinstance(raw_result, dict):
        return raw_result

    if isinstance(raw_result, str):
        try:
            return json.loads(raw_result)
        except (json.JSONDecodeError, TypeError):
            return {
                "status": "error",
                "message": raw_result,
            }

    return {}


# =========================================================
# HELPER: GET INPUT VALUE
# =========================================================

def get_input_value(inputs, possible_names):
    """Find a measurement regardless of key naming format."""

    if not isinstance(inputs, dict):
        return None

    def normalize(key):
        return str(key).lower().replace("_", "").replace(" ", "").replace("-", "")

    normalized = {
        normalize(key): value
        for key, value in inputs.items()
    }

    for name in possible_names:
        key = normalize(name)

        if key in normalized:
            return normalized[key]

    return None


# =========================================================
# DISPLAY ML TOOL RESULTS
# =========================================================

def display_tool_results(tool_results):
    """Display diabetes ML prediction results."""

    for item in tool_results:

        if item.get("tool_name") != "diabetes_prediction_tool":
            continue

        result = parse_tool_result(item.get("result", {}))

        if result.get("status") != "success":
            st.error(
                result.get(
                    "error",
                    result.get(
                        "message",
                        "Diabetes risk prediction could not be completed."
                    ),
                )
            )
            continue

        st.markdown(
            '<div class="section-heading">🩺 Diabetes Risk Assessment</div>',
            unsafe_allow_html=True,
        )

        risk_category = result.get("risk_category", "Unknown")
        probability = result.get("risk_probability_percent")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                '<div class="risk-title">RISK CATEGORY</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="risk-value">{risk_category}</div>',
                unsafe_allow_html=True,
            )

        with col2:
            st.markdown(
                '<div class="risk-title">ESTIMATED PROBABILITY</div>',
                unsafe_allow_html=True,
            )

            probability_display = (
                f"{probability}%"
                if probability is not None
                else "N/A"
            )

            st.markdown(
                f'<div class="risk-value">{probability_display}</div>',
                unsafe_allow_html=True,
            )

        if probability is not None:
            st.progress(
                max(0.0, min(1.0, float(probability) / 100))
            )

        inputs = result.get("inputs_used", {})

        if inputs:
            st.markdown("**Measurements used**")

            glucose = get_input_value(inputs, ["glucose"])

            blood_pressure = get_input_value(
                inputs,
                ["blood_pressure", "blood pressure", "bp"],
            )

            bmi = get_input_value(inputs, ["bmi"])
            age = get_input_value(inputs, ["age"])

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Glucose",
                    f"{glucose}" if glucose is not None else "N/A",
                )

            with col2:
                st.metric(
                    "Blood Pressure",
                    f"{blood_pressure}" if blood_pressure is not None else "N/A",
                )

            with col3:
                st.metric(
                    "BMI",
                    f"{bmi}" if bmi is not None else "N/A",
                )

            with col4:
                st.metric(
                    "Age",
                    f"{age}" if age is not None else "N/A",
                )

        disclaimer = result.get("disclaimer")

        if disclaimer:
            st.caption(f"ℹ️ {disclaimer}")
        else:
            st.caption(
                "This prediction is an estimate, not a medical diagnosis. "
                "Consult a qualified healthcare professional."
            )


# =========================================================
# DISPLAY GRAPH TOOL RESULTS
# =========================================================

def display_graph_tool_results(tool_results):
    """Display Neo4j diabetes knowledge graph results."""

    for item in tool_results:

        if item.get("tool_name") != "graph_query_tool":
            continue

        result = parse_tool_result(item.get("result", {}))

        st.markdown(
            '<div class="section-heading">🔗 Knowledge Graph Evidence</div>',
            unsafe_allow_html=True,
        )

        status = result.get("status")

        if status == "ok":

            query_type = result.get("query_type", "")
            entity = result.get("entity", result.get("name", ""))

            if query_type or entity:
                st.caption(
                    f"Query: {query_type} | Entity: {entity}"
                )

            graph_results = result.get("results", [])

            if not graph_results:
                st.info("No graph information was returned.")

            for index, graph_item in enumerate(graph_results, start=1):

                if isinstance(graph_item, dict):

                    title = (
                        graph_item.get("name")
                        or graph_item.get("target")
                        or graph_item.get("entity")
                        or f"Result {index}"
                    )

                    with st.expander(str(title), expanded=True):

                        for key, value in graph_item.items():

                            st.markdown(
                                f"**{key.replace('_', ' ').title()}**"
                            )

                            if isinstance(value, (dict, list)):
                                st.json(value)
                            else:
                                st.write(value)

                else:
                    st.write(graph_item)

            cautions = result.get("important_cautions", [])

            if cautions:
                st.warning("Important cautions")

                if isinstance(cautions, list):
                    for caution in cautions:
                        st.markdown(f"- {caution}")
                else:
                    st.write(cautions)

            note = result.get("note")

            if note:
                st.info(f"Note: {note}")

            relation_note = result.get("relation_note")

            if relation_note:
                st.info(f"Relationship note: {relation_note}")

            scope_note = result.get("scope_note")

            if scope_note:
                st.caption(f"Scope: {scope_note}")

            ref = result.get("ref")

            if ref:
                st.caption(f"Reference: {ref}")

        elif status == "no_results":

            st.warning(
                result.get(
                    "message",
                    "No matching information was found in the knowledge graph."
                )
            )

            scope_note = result.get("scope_note")

            if scope_note:
                st.caption(f"Scope: {scope_note}")

        elif status == "error":

            st.error(
                result.get(
                    "error",
                    "Knowledge graph query failed."
                )
            )

        else:
            st.info(
                result.get(
                    "message",
                    "No graph information available."
                )
            )


# =========================================================
# DISPLAY RAG TOOL RESULTS
# =========================================================

def display_rag_tool_results(tool_results):
    """Display retrieved RAG passages and their sources."""

    for item in tool_results:

        if item.get("tool_name") != "search_diabetes_guidelines":
            continue

        result = parse_tool_result(item.get("result", {}))

        st.markdown(
            '<div class="section-heading">📚 Retrieved Guideline Information</div>',
            unsafe_allow_html=True,
        )

        status = result.get("status")

        if status == "ok":

            passages = result.get("results", [])

            st.success(
                f"Retrieved {result.get('result_count', len(passages))} "
                "relevant passages."
            )

            st.caption(f"Search query: {result.get('query', 'N/A')}")

            highest_similarity = result.get("highest_similarity")

            if highest_similarity is not None:
                st.metric(
                    "Highest Retrieval Similarity",
                    f"{float(highest_similarity):.4f}",
                )

            for index, passage in enumerate(passages, start=1):

                source = passage.get("source_name", "Unknown source")
                pages = passage.get("pages", "N/A")
                similarity = passage.get("similarity_score")

                with st.expander(
                    f"Passage {index} — {source} (Page {pages})",
                    expanded=(index == 1),
                ):

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Source document**")
                        st.write(source)

                    with col2:
                        st.markdown("**Page number(s)**")
                        st.write(pages)

                    if similarity is not None:
                        score = float(similarity)

                        st.markdown("**Retrieval similarity**")
                        st.progress(max(0.0, min(1.0, score)))
                        st.caption(f"Score: {score:.4f}")

                    st.divider()

                    st.markdown("**Retrieved content**")
                    st.write(passage.get("content", "No content available."))

            disclaimer = result.get("disclaimer")

            if disclaimer:
                st.caption(f"ℹ️ {disclaimer}")

        elif status == "no_relevant_results":

            st.warning(result.get("message", "No relevant passages found."))

            if result.get("query"):
                st.caption(f"Search query: {result['query']}")

            if result.get("highest_similarity") is not None:
                st.caption(
                    f"Highest similarity: {result['highest_similarity']}"
                )

        elif status in ("retrieval_error", "invalid_input"):

            st.error(
                result.get("error", "Document retrieval failed.")
            )

        else:

            st.info("No RAG information is available.")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:white;">🩺 Diabetes Assistant</h2>
        <p style="color:#9ca3af;">
            AI-powered diabetes risk assessment and education
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if st.button(
        "＋ Start New Chat",
        use_container_width=True,
    ):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! 👋 I'm your Diabetes Risk Assessment "
                    "Assistant.\n\n"
                    "How can I help you today?"
                ),
                "tools_used": [],
                "tool_results": [],
            }
        ]

        st.session_state.iteration_count = 0

        st.rerun()

    st.divider()

    st.markdown("### 📋 Required Measurements")

    st.markdown(
        """
        To estimate diabetes risk, provide:

        - **Glucose:** mg/dL
        - **Blood Pressure:** Diastolic (mm Hg)
        - **BMI:** Body Mass Index
        - **Age:** Years
        """
    )

    st.divider()

    st.markdown("### 🤖 About the Assistant")

    st.markdown(
        """
        This assistant combines three AI tools:

        **1. Machine Learning**
        - Diabetes risk prediction.

        **2. Knowledge Graph**
        - Medical relationships.
        - Risk factors and interventions.

        **3. RAG / ChromaDB**
        - Clinical guidelines.
        - Retrieved document passages.
        - Source pages and references.
        """
    )

    st.divider()

    st.markdown("### 🔄 Agent Workflow")

    st.markdown(
        """
        1. Understand your question.
        2. Select the appropriate tool.
        3. Retrieve or calculate information.
        4. Generate an educational response.
        """
    )

    st.divider()

    st.markdown("### 🔢 Agent Actions")

    st.progress(
        min(st.session_state.iteration_count / 5, 1.0)
    )

    st.caption(
        f"Actions used: {st.session_state.iteration_count}/5"
    )

    st.divider()

    st.caption(
        "Educational purposes only. "
        "Not a replacement for professional medical advice."
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    '<div class="app-title">Diabetes Risk Assessment Assistant</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-subtitle">'
    'Your AI assistant for diabetes risk assessment, '
    'medical guidelines, and health education.'
    '</div>',
    unsafe_allow_html=True,
)


# =========================================================
# DISPLAY CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    role = message.get("role", "assistant")

    avatar = "🧑" if role == "user" else "🩺"

    with st.chat_message(role, avatar=avatar):

        st.markdown(
            message.get("content", "")
        )

        if role == "assistant":

            tool_results = message.get("tool_results", [])

            if tool_results:
                display_tool_results(tool_results)

                # display_graph_tool_results(tool_results)
                # display_rag_tool_results(tool_results)


# =========================================================
# CHAT INPUT
# =========================================================

user_message = st.chat_input(
    "Ask me about diabetes or provide your measurements..."
)


# =========================================================
# PROCESS USER MESSAGE
# =========================================================

if user_message:

    
    conversation_history = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in st.session_state.messages
        if message.get("role") in ("user", "assistant")
    ]

    # Add user message to session history.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_message,
        }
    )

    with st.spinner("Thinking..."):

        try:

            logger.info(
                "STREAMLIT COUNTER BEFORE AGENT: %s",
                st.session_state.iteration_count,
            )

            response = run_agent(
                user_input=user_message,
                conversation_history=conversation_history,
                initial_iteration_count=st.session_state.iteration_count,
            )

            answer = response.get(
                "answer",
                "Sorry, I couldn't generate a response.",
            )

            tools_used = response.get(
                "tools_used",
                [],
            )

            tool_results = response.get(
                "tool_results",
                [],
            )

            # Receive updated counter from agent.
            st.session_state.iteration_count = response.get(
                "iteration_count",
                st.session_state.iteration_count,
            )

            logger.info(
                "AGENT COUNTER RETURNED: %s",
                st.session_state.iteration_count,
            )

            if response.get("error"):
                logger.error(
                    "Agent returned an error: %s",
                    response["error"],
                )

            
          
            if st.session_state.iteration_count >= MAX_ITERATIONS:

                logger.info("ACTION LIMIT REACHED. RESETTING COUNTER.")
                st.session_state.iteration_count = 0

            # Reset counter when the agent completes its request
            elif response.get("request_completed", False):

                logger.info("REQUEST COMPLETED. RESETTING COUNTER.")
                st.session_state.iteration_count = 0

        except Exception as exc:

            logger.exception("Streamlit agent call failed")

            answer = (
                "Sorry, an error occurred while processing "
                "your request. Please try again."
            )

            tools_used = []
            tool_results = []

        
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "tools_used": tools_used,
                "tool_results": tool_results,
            }
        )

    st.rerun()
