import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Load environment variables from project root
load_dotenv(PROJECT_ROOT / ".env")

# Gemini configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

TEMPERATURE = 0.0

# Agent configuration
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "5"))

# Logging configuration
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOGS_DIR / "agent.log"