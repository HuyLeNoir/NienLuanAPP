"""API routes for cultural heritage RAG insights, video Q&A chat, and VectorDB management."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.config import PROCESSED_DIR
from app.services.rag_service import ChatTurn as RAGChatTurn, rag_service

router = APIRouter(tags=["RAG & Chat"])

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class ChatTurn(BaseModel):
    role: Literal["user", "model"]
    content: str


class VideoChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)


def _load_video_metadata(video_id: str) -> tuple[Path, dict]:
    if not _SAFE_ID_RE.match(video_id):
        raise HTTPException(status_code=400, detail="video_id không hợp lệ.")
    metadata_path = PROCESSED_DIR / video_id / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Chưa có kết quả phân tích cho video {video_id}. Hãy phân tích video trước.",
        )
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        return metadata_path, data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi đọc metadata: {exc}") from exc


@router.post("/api/videos/{video_id}/insight")
async def get_video_cultural_insight(video_id: str, force: bool = False):
    """Sinh hoặc lấy thuyết minh bảo tồn di sản văn hóa từ VectorDB + Gemini RAG."""
    metadata_path, metadata = _load_video_metadata(video_id)
    try:
        insight = await run_in_threadpool(
            rag_service.generate_video_insight,
            video_id,
            metadata,
            metadata_path,
            force,
        )
        return insight
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tạo thuyết minh RAG: {exc}") from exc


@router.post("/api/videos/{video_id}/chat")
async def chat_with_video(video_id: str, payload: VideoChatRequest):
    """Hỏi-đáp tương tác về video dựa trên tín hiệu đa phương thức và VectorDB RAG."""
    _, metadata = _load_video_metadata(video_id)
    history: list[RAGChatTurn] = [
        {"role": turn.role, "content": turn.content} for turn in payload.history
    ]
    try:
        response = await run_in_threadpool(
            rag_service.chat_about_video,
            video_id,
            metadata,
            payload.message.strip(),
            history,
        )
        return response
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý hội thoại RAG: {exc}") from exc


@router.post("/api/rag/reindex")
async def reindex_knowledge_base(force: bool = True):
    """Nạp lại toàn bộ tài liệu trong knowledge_base vào ChromaDB."""
    try:
        result = await run_in_threadpool(rag_service.ensure_indexed, force)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi reindex VectorDB: {exc}") from exc


@router.get("/api/rag/status")
async def get_rag_status():
    """Kiểm tra trạng thái Knowledge Base và VectorDB."""
    try:
        result = await run_in_threadpool(rag_service.ensure_indexed, False)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi kiểm tra VectorDB: {exc}") from exc
