"""视频业务逻辑 — 上传、查询、删除."""

import os
import uuid
from datetime import datetime

from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.video import Video, VideoStatus
from app.models.transcript import Transcript
from app.services.storage_service import storage_service
from app.config import settings


class VideoService:
    async def upload(
        self, db: AsyncSession, filename: str, file_obj, file_size: int, title: str = ""
    ) -> Video:
        """上传视频并创建数据库记录 (流式上传，不全部读入内存)."""
        ext = os.path.splitext(filename)[1] or ".mp4"
        object_name = f"{uuid.uuid4().hex}{ext}"

        await storage_service.upload_stream(object_name, file_obj, file_size, "video/mp4")

        video = Video(
            title=title or filename,
            original_filename=filename,
            minio_path=object_name,
            file_size=file_size,
            status=VideoStatus.uploading,
        )
        db.add(video)
        await db.commit()
        await db.refresh(video)
        return video

    async def get_video(self, db: AsyncSession, video_id: int) -> Video | None:
        result = await db.execute(select(Video).where(Video.id == video_id))
        return result.scalar_one_or_none()

    async def list_videos(
        self, db: AsyncSession, page: int = 1, page_size: int = 20, status: str | None = None
    ) -> tuple[list[Video], int]:
        stmt = select(Video)
        count_stmt = select(func.count(Video.id))

        if status:
            stmt = stmt.where(Video.status == status)
            count_stmt = count_stmt.where(Video.status == status)

        stmt = stmt.order_by(Video.created_at.desc()).offset(
            (page - 1) * page_size
        ).limit(page_size)

        result = await db.execute(stmt)
        videos = result.scalars().all()

        count_result = await db.execute(count_stmt)
        total = count_result.scalar() or 0

        return list(videos), total

    async def delete_video(self, db: AsyncSession, video_id: int) -> bool:
        video = await self.get_video(db, video_id)
        if not video:
            return False

        await storage_service.delete(video.minio_path)
        if video.audio_path:
            await storage_service.delete(video.audio_path)
        await db.delete(video)
        await db.commit()
        return True

    async def update_status(
        self, db: AsyncSession, video_id: int, status: VideoStatus
    ) -> Video | None:
        video = await self.get_video(db, video_id)
        if video:
            video.status = status
            video.updated_at = datetime.now()
            await db.commit()
            await db.refresh(video)
        return video

    async def get_transcripts(
        self, db: AsyncSession, video_id: int
    ) -> list[Transcript]:
        result = await db.execute(
            select(Transcript)
            .where(Transcript.video_id == video_id)
            .order_by(Transcript.segment_index)
        )
        return list(result.scalars().all())


video_service = VideoService()
