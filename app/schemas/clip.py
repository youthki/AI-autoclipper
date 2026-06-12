"""切片相关 Pydantic schemas."""

from datetime import datetime
from pydantic import BaseModel, Field


class ClipGenerateRequest(BaseModel):
    video_id: int
    start_time: float | None = Field(default=None, description="起始时间秒，不填则AI自动")
    end_time: float | None = Field(default=None, description="结束时间秒")
    title: str = Field(default="", max_length=255)
    query: str | None = Field(default=None, description="自然语言描述，AI自动匹配")


class ClipResponse(BaseModel):
    id: int
    video_id: int
    title: str
    start_time: float
    end_time: float
    duration: float
    ai_score: float
    highlight_type: str
    thumbnail_path: str
    audio_path: str = ""
    created_at: datetime

    model_config = {"from_attributes": True}


class ClipListResponse(BaseModel):
    items: list[ClipResponse]
    total: int
    page: int
    page_size: int
