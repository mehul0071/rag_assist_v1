import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent.parent.absolute()

KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

KNOWLEDGE_BASE_DIR.mkdir(exist_ok=True)
CHROMA_DB_DIR.mkdir(exist_ok=True)

# ----------------------------- API SETTINGS -----------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    print("⚠️  WARNING: GROQ_API_KEY not found in environment variables!")

# ----------------------------- MODEL SETTINGS -----------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# LLM_MODEL = "llama-3.3-70b-versatile"   # You can change this later
LLM_MODEL = "llama-3.1-8b-instant"
# ----------------------------- RAG SETTINGS -----------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 6   # Number of relevant chunks to retrieve

# ----------------------------- APP SETTINGS -----------------------------
APP_NAME = "Personal Knowledge Base - Second Brain"
DEBUG = True

# ----------------------------- HELPER FUNCTION -----------------------------

def get_settings():
    """Return all settings as a dictionary (useful for debugging)"""
    return {
        "app_name": APP_NAME,
        "debug": DEBUG,
        "knowledge_base_dir": str(KNOWLEDGE_BASE_DIR),
        "chroma_db_dir": str(CHROMA_DB_DIR),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
        "has_groq_key": bool(GROQ_API_KEY),
    }


# Optional: Print settings when file is imported (for debugging)
if __name__ == "__main__":
    print("Current Settings:")
    for key, value in get_settings().items():
        print(f"  {key}: {value}")