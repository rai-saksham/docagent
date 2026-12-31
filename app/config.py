"""Settings read from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
SAMPLE_DIR = ROOT / "sample_docs"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "5"))
CANDIDATES = 20
REFUSAL_THRESHOLD = float(os.getenv("REFUSAL_THRESHOLD", "-5"))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
MAX_FILE_MB = 25
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))

MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "8"))
TOOL_TIMEOUT_S = int(os.getenv("TOOL_TIMEOUT_S", "20"))
