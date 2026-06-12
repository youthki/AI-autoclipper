"""切片业务逻辑 — 创建、查询、下载，全部基于 bytes 流式上传."""

import asyncio
import subprocess
import uuid
from datetime import datetime
from io import BytesIO

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.clip import Clip, HighlightType
from app.models.subtitle import Subtitle, SubtitleFormat
from app.services.storage_service import storage_service
from app.config import settings


async def _gen_thumbnail(clip_bytes: bytes) -> bytes | None:
    """从切片 bytes 生成缩略图 JPEG bytes (FFmpeg stdin→stdout, 不落盘)."""
    cmd = [
        settings.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0",
        "-ss", "00:00:01",
        "-vframes", "1",
        "-q:v", "2",
        "-f", "image2", "pipe:1",
    ]

    def _run():
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, stderr = proc.communicate(input=clip_bytes)
        if proc.returncode != 0 or not stdout:
            return None
        return stdout

    return await asyncio.to_thread(_run)


class ClipService:
    async def create_clip(
        self,
        db: AsyncSession,
        video_id: int,
        start_time: float,
        end_time: float,
        clip_bytes: bytes,
        audio_bytes: bytes | None = None,
        subtitle_bytes: bytes | None = None,
        title: str = "",
        ai_score: float = 0.0,
        highlight_type: HighlightType = HighlightType.manual,
    ) -> Clip:
        """创建切片 — clip_bytes/audio_bytes/subtitle_bytes 直接上传 MinIO，不落盘."""
        clip_object = f"clips/{uuid.uuid4().hex}.mp4"
        await storage_service.upload_stream(
            clip_object, BytesIO(clip_bytes), len(clip_bytes), "video/mp4"
        )

        # 从 bytes 生成缩略图 (FFmpeg stdin→stdout)
        thumb_object = f"thumbnails/{uuid.uuid4().hex}.jpg"
        thumb_bytes = await _gen_thumbnail(clip_bytes)
        if thumb_bytes:
            await storage_service.upload_stream(
                thumb_object, BytesIO(thumb_bytes), len(thumb_bytes), "image/jpeg"
            )

        # 上传音频 MP3
        audio_object = ""
        if audio_bytes:
            audio_object = f"audio/{uuid.uuid4().hex}.mp3"
            await storage_service.upload_stream(
                audio_object, BytesIO(audio_bytes), len(audio_bytes), "audio/mpeg"
            )

        duration = end_time - start_time

        clip = Clip(
            video_id=video_id,
            title=title or f"切片 {datetime.now().strftime('%H:%M:%S')}",
            start_time=start_time,
            end_time=end_time,
            minio_path=clip_object,
            thumbnail_path=thumb_object if thumb_bytes else "",
            audio_path=audio_object,
            duration=duration,
            ai_score=ai_score,
            highlight_type=highlight_type,
        )
        db.add(clip)
        await db.commit()
        await db.refresh(clip)

        if subtitle_bytes:
            sub_object = f"subtitles/{uuid.uuid4().hex}.srt"
            await storage_service.upload_stream(
                sub_object, BytesIO(subtitle_bytes), len(subtitle_bytes), "text/plain"
            )
            subtitle = Subtitle(
                clip_id=clip.id,
                format=SubtitleFormat.srt,
                minio_path=sub_object,
            )
            db.add(subtitle)
            await db.commit()

        return clip

    async def get_clip(self, db: AsyncSession, clip_id: int) -> Clip | None:
        result = await db.execute(select(Clip).where(Clip.id == clip_id))
        return result.scalar_one_or_none()

    async def list_clips(
        self,
        db: AsyncSession,
        video_id: int | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Clip], int]:
        stmt = select(Clip)
        count_stmt = select(func.count(Clip.id))

        if video_id is not None:
            stmt = stmt.where(Clip.video_id == video_id)
            count_stmt = count_stmt.where(Clip.video_id == video_id)

        stmt = stmt.order_by(Clip.created_at.desc()).offset(
            (page - 1) * page_size
        ).limit(page_size)

        result = await db.execute(stmt)
        clips = result.scalars().all()

        count_result = await db.execute(count_stmt)
        total = count_result.scalar() or 0

        return list(clips), total

    async def delete_clip(self, db: AsyncSession, clip_id: int) -> bool:
        clip = await self.get_clip(db, clip_id)
        if not clip:
            return False

        if clip.minio_path:
            await storage_service.delete(clip.minio_path)
        if clip.thumbnail_path:
            await storage_service.delete(clip.thumbnail_path)
        if clip.audio_path:
            await storage_service.delete(clip.audio_path)

        await db.delete(clip)
        await db.commit()
        return True

    async def get_download_url(self, clip: Clip) -> str:
        return await storage_service.get_presigned_url(clip.minio_path)

    async def get_subtitle_download_url(self, db: AsyncSession, clip_id: int) -> str | None:
        result = await db.execute(
            select(Subtitle).where(Subtitle.clip_id == clip_id)
        )
        subtitle = result.scalar_one_or_none()
        if subtitle:
            return await storage_service.get_presigned_url(subtitle.minio_path)
        return None


clip_service = ClipService()
