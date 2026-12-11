import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# Gemini credentials
GOOGLE_API_KEY = (
    os.getenv("GOOGLE_API_KEY")
    or os.getenv("GEMINI_API_KEY")
)

if not GOOGLE_API_KEY:
    raise RuntimeError("Google Gemini API key is missing.")

# External service credentials
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be configured.")

if not TAVILY_API_KEY:
    raise RuntimeError("TAVILY_API_KEY is missing.")

# LLM configuration
GEMINI_CHAT_MODEL = os.getenv(
    "GEMINI_CHAT_MODEL",
    "gemini-3.5-flash-lite",
)

GEMINI_MAX_RETRIES = int(
    os.getenv("GEMINI_MAX_RETRIES", "1")
)

GEMINI_TIMEOUT = float(
    os.getenv("GEMINI_TIMEOUT", "60")
)

# Embedding configuration
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001",
)

GEMINI_EMBEDDING_DIM = int(
    os.getenv("GEMINI_EMBEDDING_DIM", "3072")
)

if GEMINI_EMBEDDING_DIM not in (768, 1536, 3072):
    raise ValueError("Unsupported Gemini embedding dimension.")