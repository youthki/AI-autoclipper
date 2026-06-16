"""任务处理器 — 执行具体的 AI Pipeline."""

import logging
import os
import shutil
import uuid
from io import BytesIO

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.video import Video, VideoStatus
from app.models.transcript import Transcript
from app.models.highlight import HighlightMarker, MarkerType
from app.ai.asr import asr_pipeline
from app.ai.highlight import highlight_detector
from app.config import settings
from app.ai.embeddings import embedding_service
from app.services.storage_service import storage_service
from app.utils.ffmpeg import extract_all_from_minio, build_segment_list

logger = logging.getLogger(__name__)


async def process_video(db: AsyncSession, video: Video):
    """处理视频的完整 AI Pipeline."""
    logger.info("[%s] Starting pipeline...", video.original_filename)

    cleanup_dirs: list[str] = []

    try:
        # Step 1: MinIO → FFmpeg，音频捕获到内存
        logger.info("[%s] Step 1: Audio extraction via presigned URL...", video.original_filename)
        duration, resolution, audio_bytes = await extract_all_from_minio(video.minio_path, "")
        video.duration = duration
        video.resolution = resolution

        # 上传提取的音频 WAV 到 MinIO
        audio_object = f"audio/{video.id}/{uuid.uuid4().hex}.wav"
        await storage_service.upload_stream(
            audio_object, BytesIO(audio_bytes), len(audio_bytes), "audio/wav"
        )
        video.audio_path = audio_object
        await db.commit()
        logger.info("[%s] Step 1 OK: duration=%.1fs, resolution=%s, audio=%.1fMB → MinIO",
                    video.original_filename, duration, resolution, len(audio_bytes) / (1024 * 1024))

        # Step 2: ASR 转录 (直接从内存 bytes，不上传 MinIO 中转)
        logger.info("[%s] Step 2: Running ASR from memory...", video.original_filename)
        segments = await asr_pipeline.transcribe_from_bytes(audio_bytes)
        logger.info("[%s] Step 2 OK: %d segments", video.original_filename, len(segments))
        if segments:
            logger.info("[%s] First segment: [%.1f-%.1f] %s", video.original_filename,
                        segments[0]["start"], segments[0]["end"], segments[0]["text"][:80])

        for i, seg in enumerate(segments):
            transcript = Transcript(
                video_id=video.id,
                segment_index=i,
                start_time=seg["start"],
                end_time=seg["end"],
                text=seg["text"],
                confidence=seg.get("confidence", 0.0),
            )
            db.add(transcript)
        await db.commit()
        logger.info("[%s] Step 2 saved: %d transcripts to MySQL", video.original_filename, len(segments))

        # Step 2.5: 视频片段理解+文本向量化 (VL Flash → text-embedding-v3)
        logger.info("[%s] Step 2.5: Video understanding + text embedding...", video.original_filename)
        try:
            presigned = await storage_service.get_presigned_url(video.minio_path)
            # 直接使用 Step 1 已获取的时长，无需再次探测
            duration = video.duration
            logger.info("[%s] → 时长: %.1fs (%.1f分钟) (来自 Step 1)", video.original_filename, duration, duration / 60)
            video_segs = build_segment_list(
                duration, settings.video_segment_duration, settings.video_segment_interval,
            )
            logger.info("[%s] → 片段计划: %d段 (每段%.0fs, 间隔%.0fs)",
                        video.original_filename, len(video_segs),
                        settings.video_segment_duration, settings.video_segment_interval)

            if video_segs:
                try:
                    t0 = __import__('time').time()
                    visual_ids = await embedding_service.insert_video_segments(
                        video.id, presigned, video_segs,
                    )
                    elapsed = __import__('time').time() - t0
                    logger.info("[%s] Step 2.5 OK: %d labels → text_segments (耗时 %.1fs, %.1fs/段)",
                                video.original_filename, len(visual_ids),
                                elapsed, elapsed / max(len(video_segs), 1))
                except Exception as e:
                    logger.warning("[%s] Step 2.5 VL Flash failed: %s (continuing)",
                                   video.original_filename, e)
        except Exception as e:
            logger.warning("[%s] Step 2.5 segment extraction failed: %s (continuing)",
                           video.original_filename, e)

        # Step 3: 文本向量化 + 存入 Milvus
        logger.info("[%s] Step 3: Embedding + Milvus...", video.original_filename)
        try:
            embedding_ids = await embedding_service.insert_transcripts(
                video_id=video.id,
                segments=[
                    {"segment_index": i, "start": seg["start"], "end": seg["end"], "text": seg["text"]}
                    for i, seg in enumerate(segments)
                ],
                source_type="asr",
            )
            logger.info("[%s] Step 3 OK: %d embeddings inserted to Milvus", video.original_filename, len(embedding_ids))

            result = await db.execute(
                sa.select(Transcript).where(
                    Transcript.video_id == video.id
                ).order_by(Transcript.segment_index)
            )
            transcripts = result.scalars().all()
            for t, eid in zip(transcripts, embedding_ids):
                t.embedding_id = str(eid)
            await db.commit()
            logger.info("[%s] Step 3 saved: %d embedding_ids to MySQL", video.original_filename, len(embedding_ids))
        except Exception as e:
            logger.warning("[%s] Step 3 Milvus failed: %s (continuing, will retry at end)", video.original_filename, e)

        # Step 4: 高光检测 (使用 Step 2.5 已提取的视频片段)
        logger.info("[%s] Step 4: Highlight detection...", video.original_filename)

        highlights = await highlight_detector.detect(
            segments=[
                {"segment_index": i, "start": s["start"], "end": s["end"], "text": s["text"]}
                for i, s in enumerate(segments)
            ],
        )
        logger.info("[%s] Step 4 OK: %d highlights detected", video.original_filename, len(highlights))

        for h in highlights:
            marker = HighlightMarker(
                video_id=video.id,
                start_time=h["start_time"],
                end_time=h["end_time"],
                marker_type=MarkerType(h["marker_type"]),
                confidence=h["confidence"],
                reason=h["reason"],
            )
            db.add(marker)
        await db.commit()
        logger.info("[%s] Step 4 saved: %d highlights to MySQL", video.original_filename, len(highlights))

        # Step 3.5: 兜底 — 重试失败的 embedding 入库
        try:
            from app.ai.embeddings import re_index_video_embeddings
            fixed = await re_index_video_embeddings(db, video.id)
            if fixed:
                logger.info("[%s] Step 3.5: Reindexed %d missing embeddings", video.original_filename, fixed)
        except Exception as e:
            logger.warning("[%s] Step 3.5 reindex also failed: %s", video.original_filename, e)

        # 标记完成
        video.status = VideoStatus.ready
        await db.commit()
        logger.info("[%s] Pipeline DONE: status=ready", video.original_filename)

    except Exception as e:
        video.status = VideoStatus.error
        await db.commit()
        logger.exception("[%s] Pipeline FAILED", video.original_filename)
        raise
    finally:
        for d in cleanup_dirs:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)
