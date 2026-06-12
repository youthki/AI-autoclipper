"""切片表 ORM 模型."""

import enum
from datetime import datetime

from sqlalchemy import String, Float, Integer, Enum, DateTime, ForeignKey, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class HighlightType(str, enum.Enum):
    keyword_match = "keyword_match"
    visual_change = "visual_change"
    danmaku_peak = "danmaku_peak"
    ai_decision = "ai_decision"
    manual = "manual"


class Clip(Base):
    __tablename__ = "clips"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(Integer, ForeignKey("videos.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(255), default="")
    start_time: Mapped[float] = mapped_column(Float, default=0.0)
    end_time: Mapped[float] = mapped_column(Float, default=0.0)
    minio_path: Mapped[str] = mapped_column(String(512), default="")
    thumbnail_path: Mapped[str] = mapped_column(String(512), default="")
    audio_path: Mapped[str] = mapped_column(String(512), default="")
    duration: Mapped[float] = mapped_column(Float, default=0.0)
    ai_score: Mapped[float] = mapped_column(Float, default=0.0)
    highlight_type: Mapped[HighlightType] = mapped_column(
        Enum(HighlightType), default=HighlightType.manual
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    video: Mapped["Video"] = relationship(back_populates="clips")
    subtitles: Mapped[list["Subtitle"]] = relationship(back_populates="clip", cascade="all, delete-orphan")
