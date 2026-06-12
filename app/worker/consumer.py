"""Redis 队列消费者 — 轮询任务队列并执行."""

import asyncio
import json
import logging

from app.services.cache_service import cache_service
from app.database import async_session
from app.models.task import TaskQueue, TaskStatus

logger = logging.getLogger(__name__)

TASK_QUEUE = "video:task:queue"


async def run_worker(stop_event: asyncio.Event):
    """后台 Worker 主循环，从 Redis 队列拉取任务并处理."""
    logger.info("Worker started, listening on queue: %s", TASK_QUEUE)

    while not stop_event.is_set():
        task_id = None
        video_id = None

        try:
            try:
                task_data = await cache_service.dequeue(TASK_QUEUE, timeout=5)
            except Exception as redis_err:
                logger.warning("Redis dequeue failed, reconnecting: %s", redis_err)
                try:
                    await cache_service.disconnect()
                except Exception:
                    pass
                await cache_service.connect()
                await asyncio.sleep(1)
                continue

            if task_data is None:
                continue

            video_id = task_data.get("video_id")
            task_id = task_data.get("task_id")
            logger.info("Worker picked up task %s for video %s", task_id, video_id)

            async with async_session() as db:
                if task_id:
                    task = await db.get(TaskQueue, task_id)
                    if task:
                        task.status = TaskStatus.running
                        task.progress = 0
                        await db.commit()

                from app.services.video_service import video_service
                from app.worker.processor import process_video

                video = await video_service.get_video(db, video_id)
                if video:
                    logger.info("Processing video %s: %s", video_id, video.original_filename)
                    await process_video(db, video)
                    logger.info("Video %s processing completed", video_id)

                if task_id:
                    task = await db.get(TaskQueue, task_id)
                    if task:
                        task.status = TaskStatus.completed
                        task.progress = 100
                        await db.commit()

        except Exception as e:
            import traceback
            logger.error("Worker error processing video %s: %s\n%s", video_id, repr(e), traceback.format_exc())
            if task_id:
                try:
                    async with async_session() as db:
                        task = await db.get(TaskQueue, task_id)
                        if task:
                            task.status = TaskStatus.failed
                            task.error_message = str(e)[:500]
                            await db.commit()
                except Exception as db_err:
                    logger.error("Failed to update task status: %s", db_err)
            # 短暂休眠后继续，避免快速重试
            await asyncio.sleep(2)

    logger.info("Worker stopped")


async def enqueue_video_task(video_id: int, task_id: int) -> None:
    """将视频处理任务加入 Redis 队列."""
    await cache_service.enqueue(TASK_QUEUE, {
        "video_id": video_id,
        "task_id": task_id,
    })
