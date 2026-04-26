"""Central configuration for the AI Research Agent (Groq version)."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- LLM Settings ---
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.2

# --- Embedding Settings (using HuggingFace — free, no API key needed) ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Chunking Settings ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# --- Retriever Settings ---
RETRIEVER_K = 4

# --- Memory Settings ---
MEMORY_WINDOW_K = 10

# --- FAISS Index ---
FAISS_INDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_index")

# --- Validation ---
def validate_api_key() -> bool:
    """Check whether a Groq API key is configured."""
    return bool(GROQ_API_KEY and GROQ_API_KEY != "your-groq-api-key-here")
