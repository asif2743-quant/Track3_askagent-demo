"""Central configuration for the AskAgent project."""
from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Paths
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_DIR = ROOT / "vectorstore" / "faiss_index"
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
PLOTS_DIR = OUTPUT_DIR / "plots"
GRAPHS_DIR = OUTPUT_DIR / "graphs"
LOGS_DIR = OUTPUT_DIR / "logs"

# Models
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
FAST_MODEL = os.getenv("FAST_MODEL", "openai/gpt-oss-20b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Retrieval / chunking
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 40
TOP_K = 5
CRAG_TOP_K = 6
CRAG_THRESHOLD = 0.5
CRAG_MAX_CORRECTIONS = 1

# Agent behaviour
MAX_RETRIES = 2
MAX_TOKENS = 2048
TEMPERATURE = 0.0

# Evaluation
TEST_SET_SIZE = 30
TOOL_QUESTIONS = 8
UNANSWERABLE_QUESTIONS = 4
