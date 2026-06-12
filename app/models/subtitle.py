"""字幕表 ORM 模型."""

import enum
from datetime import datetime

from sqlalchemy import String, Integer, Enum, DateTime, ForeignKey, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class SubtitleFormat(str, enum.Enum):
    srt = "srt"
    ass = "ass"
    vtt = "vtt"


class Subtitle(Base):
    __tablename__ = "subtitles"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    clip_id: Mapped[int] = mapped_column(Integer, ForeignKey("clips.id"), nullable=False)
    format: Mapped[SubtitleFormat] = mapped_column(
        Enum(SubtitleFormat), default=SubtitleFormat.srt
    )
    minio_path: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    clip: Mapped["Clip"] = relationship(back_populates="subtitles")
