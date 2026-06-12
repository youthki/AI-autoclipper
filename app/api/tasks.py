"""任务管理 + 高光标记 API 路由."""

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.task import TaskQueue
from app.models.highlight import HighlightMarker
from app.schemas.task import TaskResponse, HighlightMarkerResponse

router = APIRouter(prefix="/api/v1", tags=["tasks"])


@router.get("/tasks", response_model=list[TaskResponse])
async def list_tasks(
    video_id: int | None = None,
    status: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    stmt = select(TaskQueue).order_by(TaskQueue.created_at.desc())
    if video_id is not None:
        stmt = stmt.where(TaskQueue.video_id == video_id)
    if status:
        stmt = stmt.where(TaskQueue.status == status)
    stmt = stmt.limit(50)

    result = await db.execute(stmt)
    tasks = result.scalars().all()
    return [TaskResponse.model_validate(t) for t in tasks]


@router.get("/tasks/{task_id}")
async def get_task_progress(task_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(TaskQueue).where(TaskQueue.id == task_id)
    )
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    async def event_stream():
        last_progress = task.progress
        for _ in range(300):
            await db.refresh(task)
            if task.progress != last_progress or task.status.value in ("completed", "failed"):
                data = json.dumps({
                    "id": task.id,
                    "status": task.status.value,
                    "progress": task.progress,
                    "error": task.error_message,
                })
                yield f"data: {data}\n\n"
                last_progress = task.progress
                if task.status.value in ("completed", "failed"):
                    return
            await asyncio.sleep(2)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/highlights/{video_id}", response_model=list[HighlightMarkerResponse])
async def get_highlights(video_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(HighlightMarker)
        .where(HighlightMarker.video_id == video_id)
        .order_by(HighlightMarker.confidence.desc())
    )
    markers = result.scalars().all()
    return [HighlightMarkerResponse.model_validate(m) for m in markers]


@router.get("/health")
async def health_check():
    return {"status": "ok", "service": "video-clipper"}
