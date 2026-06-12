"""FastAPI 应用入口 — 组装路由，管理生命周期."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.database import init_db
from app.services.cache_service import cache_service
from app.services.storage_service import storage_service
from app.ai.embeddings import embedding_service
from app.worker.consumer import run_worker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

worker_stop_event = asyncio.Event()
worker_task: asyncio.Task | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理."""
    global worker_task

    # Startup
    logger.info("Starting services...")

    # Redis
    try:
        await cache_service.connect()
        logger.info("Redis connected")
    except Exception as e:
        logger.warning("Redis not available: %s. Cache/queue features limited.", e)

    # MinIO
    try:
        await storage_service.ensure_bucket()
        logger.info("MinIO connected, bucket ready")
    except Exception as e:
        logger.warning("MinIO not available: %s. File storage features limited.", e)

    # Milvus
    try:
        await embedding_service.connect_milvus()
        await embedding_service.ensure_collection()
        logger.info("Milvus connected (MilvusClient), collections ready")
    except Exception as e:
        logger.warning("Milvus not available: %s. Will retry on first use.", e)

    # MySQL
    try:
        await init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.warning("Database not available: %s. Data features limited.", e)

    # Worker
    try:
        worker_task = asyncio.create_task(run_worker(worker_stop_event))
        logger.info("Worker started")
    except Exception as e:
        logger.warning("Worker failed to start: %s", e)

    yield

    # Shutdown
    logger.info("Shutting down...")
    worker_stop_event.set()
    if worker_task:
        worker_task.cancel()
    await cache_service.disconnect()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Video Clipper AI",
    description="直播/视频智能切片AI工具",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API 路由
from app.api.videos import router as video_router
from app.api.clips import router as clip_router
from app.api.search import router as search_router
from app.api.tasks import router as task_router

app.include_router(video_router)
app.include_router(clip_router)
app.include_router(search_router)
app.include_router(task_router)

# 静态文件 (前端 SPA)
import os as _os
_static_dir = _os.path.join(_os.path.dirname(__file__), "..", "static")
if _os.path.isdir(_static_dir):
    app.mount("/", StaticFiles(directory=_static_dir, html=True), name="static")
