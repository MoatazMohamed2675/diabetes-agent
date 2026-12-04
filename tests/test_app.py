
import sys
import json
from pathlib import Path
import importlib

from streamlit.testing.v1 import AppTest


# =========================================================
# 1. PROJECT PATHS AND IMPORTS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

APP_PATH = SRC_DIR / "diabetes_agent" / "app.py"

agent_module = importlib.import_module(
    "diabetes_agent.agent.agent"
)


# =========================================================
# 2. HELPER FUNCTION
# =========================================================

def create_app():
    return AppTest.from_file(str(APP_PATH))


# =========================================================
# TEST 1: INITIAL APP RENDERING
# =========================================================

def test_app_initial_render():

    app = create_app().run()

    assert not app.exception

    assert len(app.title) > 0

    assert "Diabetes Assistant" in app.title[0].value

    assert len(app.chat_input) == 1


# =========================================================
# TEST 2: WELCOME MESSAGE AND SESSION STATE
# =========================================================

def test_welcome_message():

    app = create_app().run()

    assert not app.exception

    messages = app.session_state["messages"]

    assert len(messages) == 1

    assert messages[0]["role"] == "assistant"

    assert "Diabetes Risk Assistant" in messages[0]["content"]

    assert "Glucose" in messages[0]["content"]

    assert "BMI" in messages[0]["content"]


# =========================================================
# TEST 3: CHAT MESSAGE AND AGENT RESPONSE
# =========================================================

def test_chat_message(monkeypatch):

    def fake_run_agent(user_input, conversation_history=None):

        assert user_input == "What is diabetes?"

        return {
            "answer": "Diabetes affects how the body regulates blood glucose.",
            "tools_used": [],
            "tool_results": [],
        }

    monkeypatch.setattr(
        agent_module,
        "run_agent",
        fake_run_agent
    )

    app = create_app().run()

    app.chat_input[0].set_value(
        "What is diabetes?"
    ).run()

    assert not app.exception

    messages = app.session_state["messages"]

    assert len(messages) == 3

    assert messages[1]["role"] == "user"

    assert messages[1]["content"] == "What is diabetes?"

    assert messages[2]["role"] == "assistant"

    assert "Diabetes affects" in messages[2]["content"]


# =========================================================
# TEST 4: DISPLAY ML PREDICTION RESULTS
# =========================================================

def test_display_prediction_results():

    prediction = {
        "status": "success",
        "risk_category": "Moderate Risk",
        "risk_probability_percent": 40.54,
        "inputs_used": {
            "glucose": 140,
            "blood_pressure": 80,
            "bmi": 30,
            "age": 35,
        },
    }

    app = create_app()

    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Your estimated diabetes risk is moderate.",
            "tools_used": ["diabetes_prediction_tool"],
            "tool_results": [
                {
                    "tool_name": "diabetes_prediction_tool",
                    "result": json.dumps(prediction),
                }
            ],
        }
    ]

    app.run()

    assert not app.exception

    subheaders = [
        item.value for item in app.subheader
    ]

    assert "Moderate Risk" in subheaders

    assert "40.54%" in subheaders

    assert len(app.metric) == 4


# =========================================================
# TEST 5: START NEW CHAT
# =========================================================

def test_start_new_chat():

    app = create_app().run()

    # Simulate an existing conversation.
    app.session_state["messages"] = [
        {
            "role": "user",
            "content": "What is diabetes?",
        },
        {
            "role": "assistant",
            "content": "Diabetes affects blood glucose.",
            "tools_used": [],
            "tool_results": [],
        },
    ]

    app.run()

    assert len(app.session_state["messages"]) == 2

    # Click Start New Chat.
    app.button[0].click().run()

    assert not app.exception

    messages = app.session_state["messages"]

    assert len(messages) == 1

    assert messages[0]["role"] == "assistant"

    assert "start a new assessment" in messages[0]["content"].lower()


# =========================================================
# TEST 6: AGENT ERROR RESPONSE
# =========================================================

def test_agent_error_response(monkeypatch):

    def fake_run_agent(user_input, conversation_history=None):

        return {
            "answer": "Sorry, an error occurred while processing your request.",
            "tools_used": [],
            "tool_results": [],
            "error": "Test error",
        }

    monkeypatch.setattr(
        agent_module,
        "run_agent",
        fake_run_agent
    )

    app = create_app().run()

    app.chat_input[0].set_value(
        "Predict my diabetes risk."
    ).run()

    assert not app.exception

    messages = app.session_state["messages"]

    assert messages[-1]["role"] == "assistant"

    assert "error occurred" in messages[-1]["content"].lower()
