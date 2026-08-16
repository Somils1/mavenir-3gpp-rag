import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# -------------------------
# Data paths
# -------------------------

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

PDF_PATH = RAW_DATA_DIR / "data.pdf"

CHROMA_DIR = PROCESSED_DATA_DIR / "chroma"

CHUNKS_PATH = PROCESSED_DATA_DIR / "chunks.json"


# -------------------------
# Chroma
# -------------------------

COLLECTION_NAME = "mavenir_3gpp"


# -------------------------
# Embedding model
# -------------------------

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
# bge models need an instruction prefix on the query side for best retrieval
EMBEDDING_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# -------------------------
# Reranker
# -------------------------

RERANKER_MODEL = "BAAI/bge-reranker-base"


# -------------------------
# Groq
# -------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")


# -------------------------
# Retrieval
# -------------------------

INITIAL_RETRIEVAL_K = 20
FINAL_RETRIEVAL_K = 5


# -------------------------
# Chunking
# -------------------------

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_CLAUSE_CHARS = 1800  # a clause bigger than this gets sub-split

# -------------------------
# Evidence validation
# -------------------------

EVIDENCE_SIM_THRESHOLD = 0.55  # cosine sim below this = unsupported claim