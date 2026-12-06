import json
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from app.config import PROCESSED_DIR
from app.schemas.shared_interface import normalize_objects_metadata
from app.schemas.video import VideoMetadata
from app.services.ai_pipeline import ai_pipeline
from app.services.scoring_service import build_and_save_rag_metadata
from app.services.video_service import (
    load_processed_metadata,
    load_rag_metadata,
    validate_video_id,
    video_service,
)

router = APIRouter(prefix="/api/videos", tags=["Videos"])

def range_streamer(file_path: Path, start: int, end: int, chunk_size: int = 1024 * 512):
    """Hỗ trợ HTTP Range requests để trình duyệt có thể tua (seek) video mượt mà."""
    with open(file_path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            read_size = min(chunk_size, remaining)
            chunk = f.read(read_size)
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk

def stream_video_file(file_path: Path, request: Request):
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File video không tồn tại trên ổ đĩa.")

    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")

    # Content-type detection
    ext = file_path.suffix.lower()
    content_type = "video/mp4"
    if ext == ".webm":
        content_type = "video/webm"
    elif ext == ".ogg":
        content_type = "video/ogg"

    if range_header:
        # Range header format: "bytes=0-1000"
        bytes_prefix = "bytes="
        if not range_header.startswith(bytes_prefix):
            raise HTTPException(status_code=400, detail="Invalid Range header")

        range_str = range_header[len(bytes_prefix):]
        parts = range_str.split("-")
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1

        if start >= file_size:
            raise HTTPException(status_code=416, detail="Requested range not satisfiable")

        end = min(end, file_size - 1)
        content_length = end - start + 1

        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Content-Type": content_type,
        }
        return StreamingResponse(
            range_streamer(file_path, start, end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            headers=headers,
        )

    return FileResponse(file_path, media_type=content_type)

@router.post("/upload", response_model=VideoMetadata, status_code=status.HTTP_201_CREATED)
async def upload_video(file: UploadFile = File(...)):
    """Upload một file video mới để chuẩn bị xử lý AI."""
    try:
        meta = await video_service.save_upload_video(file)
        return meta
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi khi lưu video: {str(e)}")

@router.post("/{video_id}/analyze")
async def analyze_video(
    video_id: str,
    frame_count: int = 20,
    threshold: float = 0.7,
    force: bool = False,
):
    """Chạy pipeline audio, object detection, concept classification; hỗ trợ cache khi force=False."""
    safe_id = validate_video_id(video_id)
    video_path = video_service.get_video_path(safe_id)
    if not video_path:
        raise HTTPException(status_code=404, detail="Không tìm thấy file video gốc")

    metadata_path = PROCESSED_DIR / safe_id / "metadata.json"
    if not force and metadata_path.exists():
        try:
            cached = json.loads(metadata_path.read_text(encoding="utf-8"))
            objects_data = normalize_objects_metadata(cached)
            if cached.get("audio") and cached.get("visual_classifier") and cached.get("concepts"):
                rag_metadata_path = PROCESSED_DIR / safe_id / "rag_metadata.json"
                if not rag_metadata_path.exists():
                    await run_in_threadpool(
                        build_and_save_rag_metadata,
                        cached,
                        PROCESSED_DIR / safe_id,
                    )
                return {
                    "video_id": safe_id,
                    "results": {
                        "video_id": safe_id,
                        "audio": cached["audio"],
                        "visual_classifier": cached["visual_classifier"],
                        "objects": objects_data,
                        "concepts": cached["concepts"],
                    },
                    "cached": True,
                }
        except Exception:
            pass

    try:
        results = await run_in_threadpool(
            ai_pipeline.analyze,
            video_path,
            frame_count=frame_count,
            threshold=threshold,
            video_id=safe_id,
        )
        return {"video_id": safe_id, "results": results, "cached": False}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi khi phân tích video: {exc}") from exc

@router.get("/{video_id}/processed/metadata")
async def get_processed_metadata(video_id: str):
    """Lấy metadata.json đã lưu từ lần phân tích trước (không chạy lại pipeline)."""
    _, data = load_processed_metadata(video_id)
    return JSONResponse(content=data)


@router.get("/{video_id}/processed/rag-metadata")
async def get_processed_rag_metadata(video_id: str):
    """Lấy rag_metadata.json đã qua scoring & lọc bằng chứng (tự sinh nếu chưa có)."""
    _, data = await run_in_threadpool(load_rag_metadata, video_id)
    return JSONResponse(content=data)

@router.get("", response_model=List[VideoMetadata])
async def list_videos():
    """Lấy danh sách tất cả video đã upload."""
    return video_service.list_videos()

@router.get("/{video_id}", response_model=VideoMetadata)
async def get_video(video_id: str):
    """Lấy thông tin chi tiết của một video theo ID."""
    meta = video_service.get_video(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Không tìm thấy video")
    return meta

@router.get("/{video_id}/stream")
async def stream_original_video(video_id: str, request: Request):
    """Stream video gốc hỗ trợ tua thời gian (HTML5 Video player)."""
    video_path = video_service.get_video_path(video_id)
    if not video_path:
        raise HTTPException(status_code=404, detail="Không tìm thấy file video gốc")
    return stream_video_file(video_path, request)

@router.get("/{video_id}/processed/stream")
async def stream_processed_video(video_id: str, request: Request):
    """Stream video đã qua xử lý bởi AI (có vẽ bounding box/kết quả)."""
    video_path = video_service.get_processed_video_path(video_id)
    if not video_path:
        raise HTTPException(status_code=404, detail="Chưa có video đã xử lý cho ID này")
    return stream_video_file(video_path, request)

@router.get("/{video_id}/processed/download")
async def download_processed_video(video_id: str):
    """Tải xuống file video đã được AI xử lý."""
    video_path = video_service.get_processed_video_path(video_id)
    if not video_path:
        raise HTTPException(status_code=404, detail="Chưa có video kết quả để tải xuống")
    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"ai_processed_{video_id}.mp4"
    )
