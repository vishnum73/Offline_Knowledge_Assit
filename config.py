"""Central settings for DocMind AI.

Any value here can be overridden with an environment variable, for example in
Windows PowerShell:
    $env:DOCMIND_LLM_MODEL = "qwen2.5:3b"
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"

for _folder in (UPLOAD_DIR, CHROMA_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# Local AI models (no API keys, no cloud services)
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
LLM_MODEL = os.environ.get("DOCMIND_LLM_MODEL", "qwen2.5:3b")
EMBEDDING_MODEL = os.environ.get("DOCMIND_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OLLAMA_TIMEOUT_S = 240

# Vector database
CHROMA_COLLECTION = "docmind_chunks"

# Chunking and retrieval
CHUNK_SIZE = 800           # characters per chunk
CHUNK_OVERLAP = 150        # characters shared by neighbouring chunks
TOP_K = 5                  # passages retrieved per question
MAX_DISTANCE = 0.55        # cosine distance: lower is more similar; weaker matches are ignored

# Limits
MAX_UPLOAD_MB = 25
MIN_PDF_TEXT_CHARS = 30    # PDFs with less selectable text than this are treated as scanned
MAX_QUESTION_CHARS = 1000

NOT_FOUND_MESSAGE = "Information not found in uploaded documents."

DOCUMENT_EXTENSIONS = {".pdf": "PDF", ".docx": "Word", ".txt": "Text", ".md": "Markdown"}
CODE_EXTENSIONS = {
    ".py": "Python", ".java": "Java", ".js": "JavaScript", ".ts": "TypeScript",
    ".c": "C", ".h": "C header", ".cpp": "C++", ".cs": "C#", ".go": "Go", ".rs": "Rust",
    ".html": "HTML", ".css": "CSS", ".sql": "SQL",
}
SUPPORTED_EXTENSIONS = {**DOCUMENT_EXTENSIONS, **CODE_EXTENSIONS}
