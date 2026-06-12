"""Redis 缓存与任务队列操作封装."""

import json
from typing import Any

import redis.asyncio as redis

from app.config import settings


class CacheService:
    def __init__(self):
        self._redis: redis.Redis | None = None

    async def connect(self) -> None:
        """建立 Redis 连接."""
        self._redis = redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_keepalive=True,
            socket_connect_timeout=10,
            health_check_interval=30,
        )

    async def disconnect(self) -> None:
        """关闭 Redis 连接."""
        if self._redis:
            await self._redis.close()

    @property
    def client(self) -> redis.Redis:
        if self._redis is None:
            raise RuntimeError("Redis not connected. Call connect() first.")
        return self._redis

    # ── 缓存操作 ──

    async def get(self, key: str) -> str | None:
        return await self.client.get(key)

    async def set(self, key: str, value: str, expire: int | None = None) -> None:
        await self.client.set(key, value, ex=expire)

    async def delete(self, key: str) -> None:
        await self.client.delete(key)

    async def get_json(self, key: str) -> dict | None:
        val = await self.get(key)
        return json.loads(val) if val else None

    async def set_json(self, key: str, value: dict, expire: int | None = None) -> None:
        await self.set(key, json.dumps(value, ensure_ascii=False), expire)

    # ── 队列操作 ──

    async def enqueue(self, queue_name: str, data: dict) -> None:
        """将任务加入队列 (LPUSH)."""
        await self.client.lpush(queue_name, json.dumps(data, ensure_ascii=False))

    async def dequeue(self, queue_name: str, timeout: int = 5) -> dict | None:
        """从队列取出任务 (BRPOP)，阻塞等待."""
        result = await self.client.brpop(queue_name, timeout=timeout)
        if result is None:
            return None
        _, value = result
        return json.loads(value)

    async def queue_length(self, queue_name: str) -> int:
        return await self.client.llen(queue_name)


cache_service = CacheService()
