import os
from pathlib import Path

# ─── Base Paths ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()

DATA_DIR        = BASE_DIR / "my_data"          # Drop PDF / CSV / XLSX here
STORAGE_DIR     = BASE_DIR / "rag_storage"      # ChromaDB persisted index
EVAL_DIR        = BASE_DIR / "eval_results"     # JSON evaluation reports

# Auto-create dirs so scripts never fail on first run
for _d in [DATA_DIR, STORAGE_DIR, EVAL_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── Ollama / Model Settings ───────────────────────────────────────────────────
OLLAMA_BASE_URL     = "http://localhost:11434"
LLM_MODEL           = "llama3"                  # ollama pull llama3
EMBED_MODEL         = "nomic-embed-text"        # ollama pull nomic-embed-text
EMBED_DIMENSIONS    = 768                       # nomic-embed-text output dims

# ─── ChromaDB Settings ────────────────────────────────────────────────────────
CHROMA_COLLECTION   = "llama3_rag_collection"

# ─── Chunking / Parsing Settings ──────────────────────────────────────────────
CHUNK_SIZE          = 256       # tokens per chunk
CHUNK_OVERLAP       = 25        # overlap between chunks
WINDOW_SIZE         = 2         # sentence-window: sentences each side of match

# ─── Retrieval Settings ───────────────────────────────────────────────────────
SIMILARITY_TOP_K    = 5         # how many chunks to retrieve

# ─── Hallucination Detection Thresholds ───────────────────────────────────────
FAITHFULNESS_THRESHOLD  = 0.5   # below this → hallucination warning
RELEVANCY_THRESHOLD     = 0.5   # below this → poor retrieval warning

# ─── Response Mode ────────────────────────────────────────────────────────────
RESPONSE_MODE       = "compact"  # compact | tree_summarize | refine

# ─── General Fallback ─────────────────────────────────────────────────────────
# If retrieved context similarity is below this score, treat as general question
# and answer directly from LLM without RAG context.
FALLBACK_SCORE_THRESHOLD = 0.30
