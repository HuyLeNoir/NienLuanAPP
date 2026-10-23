from typing import Optional
from pydantic import BaseModel

class VideoMetadata(BaseModel):
    id: str
    original_name: str
    filename: str
    file_size_bytes: int
    file_size_human: str
    duration_seconds: float
    width: int
    height: int
    fps: float
    total_frames: int
    created_at: str
    stream_url: str
