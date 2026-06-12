"""AI 高光标记表 ORM 模型."""

import enum
from datetime import datetime

from sqlalchemy import String, Float, Integer, Text, Enum, DateTime, ForeignKey, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class MarkerType(str, enum.Enum):
    asr_keyword = "asr_keyword"
    visual_scene_change = "visual_scene_change"
    audio_peak = "audio_peak"
    llm_tagged = "llm_tagged"


class HighlightMarker(Base):
    __tablename__ = "highlight_markers"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(Integer, ForeignKey("videos.id"), nullable=False)
    start_time: Mapped[float] = mapped_column(Float, default=0.0)
    end_time: Mapped[float] = mapped_column(Float, default=0.0)
    marker_type: Mapped[MarkerType] = mapped_column(
        Enum(MarkerType), default=MarkerType.llm_tagged
    )
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    reason: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    video: Mapped["Video"] = relationship(back_populates="highlights")
