"""视频相关 Pydantic schemas."""

from datetime import datetime
from pydantic import BaseModel, Field


class VideoCreate(BaseModel):
    title: str = Field(default="", max_length=255)


class VideoResponse(BaseModel):
    id: int
    title: str
    original_filename: str
    duration: float
    resolution: str
    status: str
    file_size: int
    audio_path: str = ""
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class VideoListResponse(BaseModel):
    items: list[VideoResponse]
    total: int
    page: int
    page_size: int


class TranscriptSegment(BaseModel):
    segment_index: int
    start_time: float
    end_time: float
    text: str
    confidence: float


class TranscriptResponse(BaseModel):
    video_id: int
    segments: list[TranscriptSegment]
