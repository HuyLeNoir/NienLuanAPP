import sys
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.config import ALLOWED_ORIGINS, UPLOAD_DIR, OUTPUT_DIR, PROCESSED_DIR
from app.routes.video import router as video_router
from app.routes.chat import router as chat_router
from app.services.rag_service import rag_service

app = FastAPI(
    title="Video Processing API",
    version="1.0.0",
    docs_url="/docs",
    # Avoid FastAPI's incompatible OpenTelemetry get_logger() call on requests.
    telemetry={"logs": False},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/static/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/processed", StaticFiles(directory=str(PROCESSED_DIR)), name="processed")
app.mount("/static/processed", StaticFiles(directory=str(PROCESSED_DIR)), name="static_processed")

app.include_router(video_router)
app.include_router(chat_router)


@app.on_event("startup")
async def init_rag_index():
    try:
        rag_service.ensure_indexed(force=False)
    except Exception as exc:
        print(f"Warning: Không thể khởi tạo RAG index khi startup: {exc}")

@app.get("/api/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/")
async def root():
    return {"message": "Video Processing API is running!", "docs": "/docs"}
