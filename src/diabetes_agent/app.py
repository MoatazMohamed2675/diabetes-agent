
import sys
import json
from pathlib import Path

import streamlit as st


# =========================================================
# 1. PROJECT IMPORTS
# =========================================================

SRC_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(SRC_DIR))

from diabetes_agent.agent.agent import run_agent


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Diabetes Assistant",
    page_icon="🩺",
    layout="centered",
)


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* =====================================
   MAIN APPLICATION
===================================== */

.stApp {
    background-color: #FFFFFF !important;
    color: #202123 !important;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Main text */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #202123 !important;
}

.stApp p,
.stApp li,
.stApp label {
    color: #343541 !important;
}

.subtitle {
    color: #6B7280 !important;
    font-size: 14px;
}

/* =====================================
   CHAT MESSAGES
===================================== */

/* AI message */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {
    background-color: #F3F4F6 !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 15px !important;
}

/* User message */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background-color: #E8F5EF !important;
    border: 1px solid #C6E7D5 !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 15px !important;
}

/* Message text */

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong {
    color: #202123 !important;
}

/* =====================================
   CHAT INPUT
===================================== */

[data-testid="stChatInput"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D1D5DB !important;
    border-radius: 25px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}

[data-testid="stChatInput"] textarea {
    color: #202123 !important;
    -webkit-text-fill-color: #202123 !important;
    caret-color: #10A37F !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #9CA3AF !important;
    -webkit-text-fill-color: #9CA3AF !important;
}

/* =====================================
   SIDEBAR
===================================== */

[data-testid="stSidebar"] {
    background-color: #111111 !important;
}

[data-testid="stSidebar"] * {
    color: #F9FAFB !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] span {
    color: #D1D5DB !important;
}

[data-testid="stSidebar"] hr {
    border-color: #383838 !important;
}

/* =====================================
   BUTTONS
===================================== */

.stButton button {
    background-color: #10A37F !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 15px !important;
}

.stButton button p {
    color: #FFFFFF !important;
}

.stButton button:hover {
    background-color: #0B8F6E !important;
}

/* =====================================
   RESULT CARD
===================================== */

.result-card {
    background-color: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    padding: 20px !important;
    border-radius: 16px !important;
    margin: 15px 0 !important;
}

.risk-title {
    color: #64748B !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    letter-spacing: 1px;
}

.risk-value {
    color: #111827 !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    margin: 8px 0 20px 0 !important;
}

/* =====================================
   METRICS
===================================== */

[data-testid="stMetric"] {
    background-color: #F8FAFC !important;
    border: 1px solid #E5E7EB !important;
    padding: 16px !important;
    border-radius: 13px !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #64748B !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #111827 !important;
}

/* =====================================
   PROGRESS
===================================== */

.stProgress > div > div > div {
    background-color: #10A37F !important;
}

/* =====================================
   ALERTS
===================================== */

[data-testid="stAlert"] {
    background-color: #F3F4F6 !important;
}

[data-testid="stAlert"] p {
    color: #202123 !important;
}

/* =====================================
   DIVIDERS AND LINKS
===================================== */

hr {
    border-color: #E5E7EB !important;
}

a {
    color: #0B8F6E !important;
}

/* =====================================
   HIDE STREAMLIT BRANDING
===================================== */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. SESSION STATE
# =========================================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 I'm your **Diabetes Risk Assistant**.\n\n"
                "I can help you understand your diabetes risk "
                "using four health measurements:\n\n"
                "- Glucose level\n"
                "- Diastolic blood pressure\n"
                "- BMI\n"
                "- Age\n\n"
                "You can provide all four measurements together "
                "or tell me one at a time."
            ),
            "tools_used": [],
            "tool_results": [],
        }
    ]


# =========================================================
# 5. RESULT DISPLAY FUNCTION
# =========================================================

def get_input_value(inputs, possible_names):

    """
    Get an input value while supporting different
    possible key formats from the ML tool.
    """

    if not isinstance(inputs, dict):
        return "N/A"

    normalized = {
        str(key).lower().replace("_", "").replace(" ", ""): value
        for key, value in inputs.items()
    }

    for name in possible_names:

        key = name.lower().replace("_", "").replace(" ", "")

        if key in normalized:
            return normalized[key]

    return "N/A"


def display_tool_results(tool_results):

    """
    Display the structured output returned by the ML tool.
    """

    for tool_result in tool_results:

        if tool_result.get("tool_name") != "diabetes_prediction_tool":
            continue

        raw_result = tool_result.get("result")

        try:

            if isinstance(raw_result, str):
                prediction = json.loads(raw_result)

            elif isinstance(raw_result, dict):
                prediction = raw_result

            else:
                continue

        except (json.JSONDecodeError, TypeError):
            st.warning(
                "The prediction result could not be displayed."
            )
            continue

        if prediction.get("status") != "success":

            st.warning(
                prediction.get(
                    "error",
                    "The prediction could not be completed."
                )
            )
            continue

        # ---------------------------------------------
        # EXTRACT RESULT
        # ---------------------------------------------

        risk = prediction.get(
            "risk_category",
            "Unavailable"
        )

        probability = float(
            prediction.get(
                "risk_probability_percent",
                0
            )
        )

        inputs = prediction.get(
            "inputs_used",
            {}
        )

        glucose = get_input_value(
            inputs,
            ["glucose"]
        )

        blood_pressure = get_input_value(
            inputs,
            ["blood_pressure", "bloodpressure", "bp"]
        )

        bmi = get_input_value(
            inputs,
            ["bmi"]
        )

        age = get_input_value(
            inputs,
            ["age"]
        )

        # ---------------------------------------------
        # RISK RESULT
        # ---------------------------------------------

        st.divider()

        st.markdown("## Your Risk Assessment")

            # Risk category and probability
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**RISK CATEGORY**")
            st.subheader(risk)

        with col2:
            st.markdown("**ESTIMATED PROBABILITY**")
            st.subheader(f"{probability:.2f}%")

        # ---------------------------------------------
        # PROGRESS BAR
        # ---------------------------------------------

        st.progress(
            min(
                max(probability / 100, 0.0),
                1.0
            )
        )

        # ---------------------------------------------
        # MEASUREMENTS
        # ---------------------------------------------

        st.markdown("### Measurements Used")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Glucose",
                f"{glucose} mg/dL"
            )

            st.metric(
                "BMI",
                bmi
            )

        with col2:

            st.metric(
                "Blood Pressure",
                f"{blood_pressure} mm Hg"
            )

            st.metric(
                "Age",
                f"{age} years"
            )

        st.caption(
            "Educational estimate only. This is not a medical diagnosis."
        )


# =========================================================
# 6. HEADER
# =========================================================

st.title("🩺 Diabetes Assistant")

st.markdown(
    """
    <p class="subtitle">
        Your AI-powered diabetes risk assessment assistant
    </p>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🩺 Diabetes Assistant")

    st.caption(
        "Your health assessment companion"
    )

    st.divider()

    st.markdown("### Required Measurements")

    st.markdown("""
    - **Glucose:** mg/dL
    - **Blood Pressure:** mm Hg (diastolic)
    - **BMI:** Body Mass Index
    - **Age:** Years
    """)

    st.divider()

    st.markdown("### About")

    st.write(
        "This application uses a Gemini-powered LangGraph "
        "agent connected to a trained Machine Learning model."
    )

    st.divider()

    st.markdown("### Agent Workflow")

    st.caption("""
    1. Understand your message.
    2. Collect missing measurements.
    3. Decide whether to call the ML tool.
    4. Explain the prediction.
    """)

    st.divider()

    st.caption(
        "Educational use only. Not a medical diagnosis."
    )

    if st.button(
        "🔄 Start New Chat",
        use_container_width=True,
    ):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello again! 👋 Let's start a new assessment.\n\n"
                    "You can provide your four measurements "
                    "together or one at a time."
                ),
                "tools_used": [],
                "tool_results": [],
            }
        ]

        st.rerun()


# =========================================================
# 8. DISPLAY CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

        # Display tools used by the agent
        tools_used = message.get(
            "tools_used",
            []
        )

        if tools_used:

            st.caption(
                "Tools used: " + ", ".join(tools_used)
            )

        # Display previous prediction results
        display_tool_results(
            message.get("tool_results", [])
        )


# =========================================================
# 9. CHAT INPUT
# =========================================================

user_message = st.chat_input(
    "Message Diabetes Assistant..."
)


if user_message:

    # Save the latest user message
    st.session_state.messages.append({

        "role": "user",

        "content": user_message,

    })

    # Previous conversation, excluding the latest message
    conversation_history = st.session_state.messages[:-1]

    # Run the LangGraph agent
    with st.spinner("Thinking..."):

        result = run_agent(

            user_input=user_message,

            conversation_history=conversation_history,

        )

    response = result.get(
        "answer",
        "Sorry, I couldn't generate a response."
    )

    tools_used = result.get(
        "tools_used",
        []
    )

    tool_results = result.get(
        "tool_results",
        []
    )

    # Save the complete assistant response
    st.session_state.messages.append({

        "role": "assistant",

        "content": response,

        "tools_used": tools_used,

        "tool_results": tool_results,

    })

    # Rerun to display the saved conversation consistently
    st.rerun()
