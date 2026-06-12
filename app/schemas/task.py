"""任务相关 Pydantic schemas."""

from datetime import datetime
from pydantic import BaseModel


class TaskResponse(BaseModel):
    id: int
    video_id: int
    task_type: str
    status: str
    progress: int
    result_json: dict | None
    error_message: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class HighlightMarkerResponse(BaseModel):
    id: int
    video_id: int
    start_time: float
    end_time: float
    marker_type: str
    confidence: float
    reason: str

    model_config = {"from_attributes": True}
