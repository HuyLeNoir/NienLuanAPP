import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import HTTPException, UploadFile

from app.config import ALLOWED_EXTENSIONS, OUTPUT_DIR, PROCESSED_DIR, UPLOAD_DIR
from app.schemas.shared_interface import PersistedVideoMetadata, RAGMetadata
from app.schemas.video import VideoMetadata
from app.services.scoring_service import build_and_save_rag_metadata

# Try importing cv2, provide fallback if not installed yet
try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_video_id(video_id: str) -> str:
    """Validate that video_id is safe for filesystem path construction."""
    if not _SAFE_ID_RE.match(video_id):
        raise HTTPException(status_code=400, detail="video_id không hợp lệ.")
    return video_id


def load_processed_metadata(video_id: str) -> tuple[Path, PersistedVideoMetadata]:
    """Load processed metadata.json for a video_id or raise HTTPException(404/500)."""
    safe_id = validate_video_id(video_id)
    metadata_path = PROCESSED_DIR / safe_id / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Chưa có kết quả phân tích cho video {safe_id}. Hãy phân tích video trước.",
        )
    try:
        data: PersistedVideoMetadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return metadata_path, data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi đọc metadata: {exc}") from exc


def load_rag_metadata(video_id: str) -> tuple[Path, RAGMetadata]:
    """Load rag_metadata.json for a video_id, or build it from metadata.json if missing."""
    safe_id = validate_video_id(video_id)
    video_dir = PROCESSED_DIR / safe_id
    rag_path = video_dir / "rag_metadata.json"
    if rag_path.exists():
        try:
            data: RAGMetadata = json.loads(rag_path.read_text(encoding="utf-8"))
            return rag_path, data
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi đọc rag_metadata: {exc}") from exc

    _, raw_metadata = load_processed_metadata(safe_id)
    try:
        rag_data = build_and_save_rag_metadata(raw_metadata, output_dir=video_dir)
        return rag_path, rag_data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tạo rag_metadata: {exc}") from exc


class VideoService:
    def __init__(self):
        self.metadata_file = UPLOAD_DIR / "videos_meta.json"
        self._cache: Dict[str, VideoMetadata] = {}
        self._lock = threading.Lock()
        self._load_meta()

    def _load_meta(self):
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        self._cache[k] = VideoMetadata(**v)
            except Exception as e:
                print(f"[VideoService] Lỗi khi load metadata: {e}")

    def _save_meta(self):
        try:
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                serializable = {k: v.model_dump() for k, v in self._cache.items()}
                json.dump(serializable, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[VideoService] Lỗi khi lưu metadata: {e}")

    def format_size(self, size_bytes: int) -> str:
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} PB"

    async def save_upload_video(self, file: UploadFile) -> VideoMetadata:
        # Check extension
        ext = Path(file.filename or "video.mp4").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Định dạng video không được hỗ trợ: {ext}. Hãy dùng: {', '.join(ALLOWED_EXTENSIONS)}")

        video_id = str(uuid.uuid4())
        safe_filename = f"{video_id}{ext}"
        destination_path = UPLOAD_DIR / safe_filename

        # Write file in chunks to prevent memory overflow
        size_bytes = 0
        with open(destination_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                buffer.write(chunk)
                size_bytes += len(chunk)

        # Extract video properties via OpenCV
        duration = 0.0
        width = 0
        height = 0
        fps = 0.0
        total_frames = 0

        if HAS_OPENCV:
            cap = None
            try:
                cap = cv2.VideoCapture(str(destination_path))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    if fps > 0 and total_frames > 0:
                        duration = round(total_frames / fps, 2)
            except Exception as e:
                print(f"[VideoService] Lỗi đọc thông số video bằng OpenCV: {e}")
            finally:
                if cap is not None:
                    cap.release()

        meta = VideoMetadata(
            id=video_id,
            original_name=file.filename or safe_filename,
            filename=safe_filename,
            file_size_bytes=size_bytes,
            file_size_human=self.format_size(size_bytes),
            duration_seconds=duration,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            stream_url=f"/api/videos/{video_id}/stream"
        )

        with self._lock:
            self._cache[video_id] = meta
            self._save_meta()
        return meta

    def get_video(self, video_id: str) -> Optional[VideoMetadata]:
        with self._lock:
            return self._cache.get(video_id)

    def list_videos(self) -> List[VideoMetadata]:
        with self._lock:
            return sorted(list(self._cache.values()), key=lambda x: x.created_at, reverse=True)

    def get_video_path(self, video_id: str) -> Optional[Path]:
        meta = self.get_video(video_id)
        if not meta:
            return None
        path = UPLOAD_DIR / meta.filename
        return path if path.exists() else None

    def get_processed_video_path(self, video_id: str) -> Optional[Path]:
        # Supported processed formats
        for ext in [".mp4", ".webm", ".avi"]:
            path = OUTPUT_DIR / f"{video_id}_processed{ext}"
            if path.exists():
                return path
        return None

# Singleton instance
video_service = VideoService()
