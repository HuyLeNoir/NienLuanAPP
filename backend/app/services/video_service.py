import os
import uuid
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List
from fastapi import UploadFile
from app.config import UPLOAD_DIR, OUTPUT_DIR, ALLOWED_EXTENSIONS
from app.schemas.video import VideoMetadata

# Try importing cv2, provide fallback if not installed yet
try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

class VideoService:
    def __init__(self):
        self.metadata_file = UPLOAD_DIR / "videos_meta.json"
        self._cache: Dict[str, VideoMetadata] = {}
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
            try:
                cap = cv2.VideoCapture(str(destination_path))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    if fps > 0 and total_frames > 0:
                        duration = round(total_frames / fps, 2)
                    cap.release()
            except Exception as e:
                print(f"[VideoService] Lỗi đọc thông số video bằng OpenCV: {e}")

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

        self._cache[video_id] = meta
        self._save_meta()
        return meta

    def get_video(self, video_id: str) -> Optional[VideoMetadata]:
        return self._cache.get(video_id)

    def list_videos(self) -> List[VideoMetadata]:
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
