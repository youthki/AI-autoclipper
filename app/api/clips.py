"""切片管理 API 路由."""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.schemas.clip import ClipGenerateRequest, ClipResponse, ClipListResponse
from app.services.clip_service import clip_service
from app.services.video_service import video_service
from app.services.storage_service import storage_service
from app.models.clip import HighlightType
from app.ai.clipper import clip_generator

router = APIRouter(prefix="/api/v1/clips", tags=["clips"])


@router.post("/generate", response_model=ClipResponse)
async def generate_clip(
    req: ClipGenerateRequest,
    db: AsyncSession = Depends(get_db),
):
    """提交切片生成任务 (全程流式，不落盘)."""
    video = await video_service.get_video(db, req.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    if req.start_time is not None and req.end_time is not None:
        start, end = req.start_time, req.end_time
    else:
        start, end = 0.0, video.duration

    transcripts = await video_service.get_transcripts(db, req.video_id)

    result = await clip_generator.generate(
        video_object=video.minio_path,
        start=start,
        end=end,
        title=req.title,
        transcript_segments=[
            {"start": t.start_time, "end": t.end_time, "text": t.text}
            for t in transcripts
        ],
    )

    highlight_type = HighlightType.ai_decision

    clip = await clip_service.create_clip(
        db=db,
        video_id=req.video_id,
        start_time=start,
        end_time=end,
        clip_bytes=result["clip_bytes"],
        audio_bytes=result.get("audio_bytes"),
        subtitle_bytes=result.get("subtitle_bytes"),
        title=req.title,
        highlight_type=highlight_type,
    )

    return ClipResponse.model_validate(clip)


@router.get("", response_model=ClipListResponse)
async def list_clips(
    video_id: int | None = None,
    page: int = 1,
    page_size: int = 20,
    db: AsyncSession = Depends(get_db),
):
    clips, total = await clip_service.list_clips(
        db=db, video_id=video_id, page=page, page_size=page_size
    )
    return ClipListResponse(
        items=[ClipResponse.model_validate(c) for c in clips],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{clip_id}", response_model=ClipResponse)
async def get_clip(clip_id: int, db: AsyncSession = Depends(get_db)):
    clip = await clip_service.get_clip(db, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    return ClipResponse.model_validate(clip)


@router.get("/{clip_id}/stream")
async def stream_clip(clip_id: int, db: AsyncSession = Depends(get_db)):
    """在线播放切片视频 (流式传输，分块读取)."""
    clip = await clip_service.get_clip(db, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    return StreamingResponse(
        storage_service.stream_download(clip.minio_path),
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"},
    )


@router.get("/{clip_id}/download")
async def download_clip(clip_id: int, db: AsyncSession = Depends(get_db)):
    """下载切片视频 (流式传输)."""
    clip = await clip_service.get_clip(db, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    from urllib.parse import quote
    filename = (clip.title or "clip") + ".mp4"
    encoded = quote(filename)
    return StreamingResponse(
        storage_service.stream_download(clip.minio_path),
        media_type="video/mp4",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded}",
        },
    )


@router.get("/{clip_id}/thumbnail")
async def stream_thumbnail(clip_id: int, db: AsyncSession = Depends(get_db)):
    """获取切片缩略图 (JPEG 流式传输)."""
    clip = await clip_service.get_clip(db, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    if not clip.thumbnail_path:
        raise HTTPException(status_code=404, detail="Thumbnail not available")

    return StreamingResponse(
        storage_service.stream_download(clip.thumbnail_path),
        media_type="image/jpeg",
        headers={"Accept-Ranges": "bytes"},
    )


@router.get("/{clip_id}/audio")
async def stream_audio(clip_id: int, db: AsyncSession = Depends(get_db)):
    """在线播放切片音频 (MP3 流式传输)."""
    clip = await clip_service.get_clip(db, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    if not clip.audio_path:
        raise HTTPException(status_code=404, detail="Audio not available")

    return StreamingResponse(
        storage_service.stream_download(clip.audio_path),
        media_type="audio/mpeg",
        headers={"Accept-Ranges": "bytes"},
    )


@router.get("/{clip_id}/subtitle")
async def view_subtitle(clip_id: int, db: AsyncSession = Depends(get_db)):
    """在线查看字幕 (UTF-8)."""
    from app.models.subtitle import Subtitle
    from sqlalchemy import select
    result = await db.execute(select(Subtitle).where(Subtitle.clip_id == clip_id))
    subtitle = result.scalar_one_or_none()
    if not subtitle:
        raise HTTPException(status_code=404, detail="Subtitle not found")
    data = await storage_service.download(subtitle.minio_path)
    return Response(
        content=data,
        media_type="text/plain; charset=utf-8",
    )


@router.delete("/{clip_id}")
async def delete_clip(clip_id: int, db: AsyncSession = Depends(get_db)):
    deleted = await clip_service.delete_clip(db, clip_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Clip not found")
    return {"ok": True}
