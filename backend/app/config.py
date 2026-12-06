import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
OUTPUT_DIR = STORAGE_DIR / "outputs"
PROCESSED_DIR = BASE_DIR / "processed"
WEIGHTS_DIR = BASE_DIR / "weights"
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"
VECTORDB_DIR = STORAGE_DIR / "vectordb"

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
VECTORDB_DIR.mkdir(parents=True, exist_ok=True)

# Video configuration
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_FILE_SIZE_MB = 500
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# CORS
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

# AI & RAG Runtime Settings
def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


PRELOAD_AI_MODELS: bool = _env_bool("PRELOAD_AI_MODELS", True)
ROBOFLOW_MAX_WORKERS: int = max(1, int(os.getenv("ROBOFLOW_MAX_WORKERS", "4")))
CLEANUP_RAW_FRAMES: bool = _env_bool("CLEANUP_RAW_FRAMES", True)

