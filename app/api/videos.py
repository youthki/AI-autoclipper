"""视频管理 API 路由."""

import asyncio
import logging
import os
import subprocess
from io import BytesIO

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Form
from fastapi.responses import StreamingResponse
from sqlalchemy import delete as sa_delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.schemas.video import VideoResponse, VideoListResponse, TranscriptResponse, TranscriptSegment
from app.services.video_service import video_service
from app.services.storage_service import storage_service
from app.models.task import TaskQueue, TaskType, TaskStatus
from app.models.transcript import Transcript
from app.models.highlight import HighlightMarker
from app.worker.consumer import enqueue_video_task

logger = logging.getLogger(__name__)


async def _transcode_stream(presigned_url: str):
    """FFmpeg 实时转码 → H.264 + AAC → async generator.

    解决原始 HEVC 视频在浏览器中无法播放的问题。
    """
    cmd = [
        settings.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
        "-i", presigned_url,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-f", "mp4", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    loop = asyncio.get_running_loop()
    try:
        while True:
            chunk = await loop.run_in_executor(None, proc.stdout.read, 1024 * 1024)
            if not chunk:
                break
            yield chunk
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

router = APIRouter(prefix="/api/v1/videos", tags=["videos"])


@router.post("/upload", response_model=VideoResponse)
async def upload_video(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    db: AsyncSession = Depends(get_db),
):
    """上传视频文件 (流式 — 不全部读入内存)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    # 获取文件大小（不全部读取到内存）
    # FastAPI UploadFile.file 是 SpooledTemporaryFile，写入后指针在末尾，
    # 必须 seek 回开头才能被后续 upload_stream 正确读取。
    file.file.seek(0, os.SEEK_END)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size == 0:
        raise HTTPException(status_code=400, detail="File is empty")

    video = await video_service.upload(
        db=db,
        filename=file.filename,
        file_obj=file.file,
        file_size=file_size,
        title=title,
    )
    return VideoResponse.model_validate(video)


@router.get("", response_model=VideoListResponse)
async def list_videos(
    page: int = 1,
    page_size: int = 20,
    status: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """视频列表，支持分页和状态筛选."""
    videos, total = await video_service.list_videos(
        db=db, page=page, page_size=page_size, status=status
    )
    return VideoListResponse(
        items=[VideoResponse.model_validate(v) for v in videos],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{video_id}", response_model=VideoResponse)
async def get_video(video_id: int, db: AsyncSession = Depends(get_db)):
    """获取视频详情."""
    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return VideoResponse.model_validate(video)


@router.delete("/{video_id}")
async def delete_video(video_id: int, db: AsyncSession = Depends(get_db)):
    """删除视频及所有关联数据."""
    deleted = await video_service.delete_video(db, video_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Video not found")
    return {"ok": True}


@router.post("/{video_id}/process")
async def process_video(video_id: int, db: AsyncSession = Depends(get_db)):
    """手动触发视频 AI 处理."""
    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    from app.models.video import VideoStatus
    video.status = VideoStatus.processing
    await db.commit()

    # 创建处理任务并入队
    task = TaskQueue(
        video_id=video.id,
        task_type=TaskType.analyze,
        status=TaskStatus.pending,
    )
    db.add(task)
    await db.commit()
    await db.refresh(task)

    await enqueue_video_task(video.id, task.id)

    return {"ok": True, "task_id": task.id, "video_id": video.id}


@router.get("/{video_id}/transcript", response_model=TranscriptResponse)
async def get_transcript(video_id: int, db: AsyncSession = Depends(get_db)):
    """获取视频的完整转录文本."""
    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    transcripts = await video_service.get_transcripts(db, video_id)
    return TranscriptResponse(
        video_id=video_id,
        segments=[
            TranscriptSegment(
                segment_index=t.segment_index,
                start_time=t.start_time,
                end_time=t.end_time,
                text=t.text,
                confidence=t.confidence,
            )
            for t in transcripts
        ],
    )


@router.get("/{video_id}/stream")
async def stream_video(video_id: int, db: AsyncSession = Depends(get_db)):
    """在线播放原视频 (FFmpeg 实时转码为 H.264，兼容浏览器)."""
    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    presigned = await storage_service.get_presigned_url(video.minio_path)
    return StreamingResponse(
        _transcode_stream(presigned),
        media_type="video/mp4",
    )


@router.get("/{video_id}/audio")
async def stream_video_audio(video_id: int, db: AsyncSession = Depends(get_db)):
    """在线播放原视频提取的音频 (WAV 流式传输)."""
    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if not video.audio_path:
        raise HTTPException(status_code=404, detail="Audio not available (video may not be processed yet)")

    return StreamingResponse(
        storage_service.stream_download(video.audio_path),
        media_type="audio/wav",
        headers={"Accept-Ranges": "bytes"},
    )


@router.post("/{video_id}/reindex")
async def reindex_embeddings(video_id: int, db: AsyncSession = Depends(get_db)):
    """兜底：对 embedding_id 为空的 transcript 重新向量化入库."""
    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    from app.ai.embeddings import re_index_video_embeddings

    try:
        fixed = await re_index_video_embeddings(db, video_id)
        return {"ok": True, "video_id": video_id, "fixed": fixed}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reindex failed: {e}")


@router.post("/{video_id}/reprocess/text")
async def reprocess_text(video_id: int, db: AsyncSession = Depends(get_db)):
    """补偿文本向量：重新 ASR + 文本 Embedding，覆盖旧数据."""
    from app.models.video import VideoStatus
    from app.ai.asr import asr_pipeline
    from app.ai.embeddings import embedding_service

    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.status != VideoStatus.ready:
        raise HTTPException(status_code=400, detail="仅已完成状态的视频支持补偿")

    if not video.audio_path:
        raise HTTPException(status_code=400, detail="未找到音频文件，请重新上传视频处理")

    logger.info("[%s] 补偿文本向量: 开始", video.original_filename)

    try:
        # 1. 获取音频大小 → 决定内存还是落盘
        obj_info = storage_service.client.stat_object(settings.minio_bucket, video.audio_path)
        audio_size_mb = (obj_info.size if hasattr(obj_info, 'size') else 0) / (1024 * 1024)
        threshold_mb = settings.audio_memory_threshold_mb
        logger.info("[%s] 音频大小: %.1f MB (阈值: %.0f MB)", video.original_filename, audio_size_mb, threshold_mb)

        audio_file = None  # 落盘路径，处理完清理
        if audio_size_mb > threshold_mb:
            import tempfile
            audio_file = tempfile.mktemp(suffix=".wav")
            await storage_service.download_to_file(video.audio_path, audio_file)
            logger.info("[%s] 音频已落盘: %s", video.original_filename, audio_file)
            audio_bytes = None
        else:
            audio_bytes = await storage_service.download(video.audio_path)
            logger.info("[%s] 音频已加载到内存: %.1f MB", video.original_filename, audio_size_mb)

        # 2. 删除旧 Transcript 记录
        await db.execute(sa_delete(Transcript).where(Transcript.video_id == video_id))
        # 删除旧高光（依赖 transcript）
        await db.execute(sa_delete(HighlightMarker).where(HighlightMarker.video_id == video_id))
        await db.commit()
        logger.info("[%s] 旧 Transcript/Highlight 已清除", video.original_filename)

        # 3. 删除旧文本向量
        await embedding_service.delete_text_by_video(video_id)

        # 4. 重新 ASR
        if audio_file:
            segments = await asr_pipeline.transcribe_from_audio(audio_file)
        else:
            segments = await asr_pipeline.transcribe_from_bytes(audio_bytes)
        logger.info("[%s] ASR 完成: %d 段", video.original_filename, len(segments))

        # 5. 保存新 Transcript
        for i, seg in enumerate(segments):
            t = Transcript(
                video_id=video.id,
                segment_index=i,
                start_time=seg["start"],
                end_time=seg["end"],
                text=seg["text"],
                confidence=seg.get("confidence", 0.0),
            )
            db.add(t)
        await db.commit()
        logger.info("[%s] Transcript 已保存: %d 条", video.original_filename, len(segments))

        # 6. 文本向量化 + 入库
        if segments:
            eids = await embedding_service.insert_transcripts(
                video_id=video.id,
                segments=[
                    {"segment_index": i, "start": seg["start"], "end": seg["end"], "text": seg["text"]}
                    for i, seg in enumerate(segments)
                ],
            )
            logger.info("[%s] 文本向量已入库: %d 条", video.original_filename, len(eids))

        logger.info("[%s] 补偿文本向量: 完成", video.original_filename)
        return {"ok": True, "video_id": video_id, "segments": len(segments)}
    except Exception as e:
        logger.exception("[%s] 补偿文本向量失败", video.original_filename)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if audio_file and os.path.exists(audio_file):
            os.unlink(audio_file)
            logger.info("[%s] 临时音频文件已清理: %s", video.original_filename, audio_file)


@router.post("/{video_id}/reprocess/visual")
async def reprocess_visual(video_id: int, db: AsyncSession = Depends(get_db)):
    """补偿画面向量：重新提取视频片段 + VL Flash 理解 + text-embedding-v3，覆盖旧数据."""
    from app.models.video import VideoStatus
    from app.ai.embeddings import embedding_service
    from app.utils.ffmpeg import build_segment_list

    video = await video_service.get_video(db, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.status != VideoStatus.ready:
        raise HTTPException(status_code=400, detail="仅已完成状态的视频支持补偿")

    logger.info("[%s] 补偿视觉向量: 开始", video.original_filename)

    try:
        # 1. 删除旧视觉向量
        await embedding_service.delete_visual_by_video(video_id)

        # 2. 获取预签名 URL + 构建片段列表
        presigned = await storage_service.get_presigned_url(video.minio_path)
        video_segs = build_segment_list(
            video.duration, settings.video_segment_duration, settings.video_segment_interval,
        )
        logger.info("[%s] 片段计划: %d 段 (时长 %.1fs)", video.original_filename, len(video_segs), video.duration)

        # 3. 提取+向量化
        if video_segs:
            visual_ids = await embedding_service.insert_video_segments(
                video.id, presigned, video_segs,
            )
            logger.info("[%s] 视觉向量已入库: %d 条", video.original_filename, len(visual_ids))

        logger.info("[%s] 补偿视觉向量: 完成", video.original_filename)
        return {"ok": True, "video_id": video_id, "segments": len(video_segs)}
    except Exception as e:
        logger.exception("[%s] 补偿视觉向量失败", video.original_filename)
        raise HTTPException(status_code=500, detail=str(e))
