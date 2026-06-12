"""MinIO 对象存储操作封装 — 全部流式读写，避免大文件全部加载到内存."""

import os
from datetime import timedelta
from typing import Generator

from minio import Minio
from minio.error import S3Error

from app.config import settings

# 流式读写分块大小: 8MB
STREAM_CHUNK_SIZE = 8 * 1024 * 1024


class StorageService:
    def __init__(self):
        self._client = Minio(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        self._bucket = settings.minio_bucket

    @property
    def client(self) -> Minio:
        return self._client

    @property
    def bucket(self) -> str:
        return self._bucket

    async def ensure_bucket(self) -> None:
        """确保 bucket 存在，不存在则创建."""
        exists = self._client.bucket_exists(self._bucket)
        if not exists:
            self._client.make_bucket(self._bucket)

    async def upload_stream(
        self, object_name: str, file_obj, length: int,
        content_type: str = "application/octet-stream",
    ) -> str:
        """流式上传 — file_obj 是类文件对象（如 SpooledTemporaryFile），分块读取上传，不全部加载到内存."""
        self._client.put_object(
            bucket_name=self._bucket,
            object_name=object_name,
            data=file_obj,
            length=length,
            content_type=content_type,
        )
        return object_name

    async def upload_file(
        self, object_name: str, file_path: str, content_type: str = "video/mp4"
    ) -> str:
        """上传本地文件 (MinIO fput_object 内部流式读取)."""
        self._client.fput_object(
            bucket_name=self._bucket,
            object_name=object_name,
            file_path=file_path,
            content_type=content_type,
        )
        return object_name

    async def download_to_file(self, object_name: str, local_path: str) -> str:
        """下载对象直接写入磁盘 — 不经过内存缓冲，适合大文件."""
        self._client.fget_object(
            bucket_name=self._bucket,
            object_name=object_name,
            file_path=local_path,
        )
        return local_path

    async def download(self, object_name: str) -> bytes:
        """下载文件全部内容到内存 — 仅适合小文件（字幕等 KB 级别）."""
        response = self._client.get_object(self._bucket, object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def stream_download(
        self, object_name: str, chunk_size: int = STREAM_CHUNK_SIZE
    ) -> Generator[bytes, None, None]:
        """流式下载 — 返回同步分块生成器，适合 HTTP StreamingResponse，每次只持有 chunk_size 内存."""
        response = self._client.get_object(self._bucket, object_name)
        try:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        finally:
            response.close()
            response.release_conn()

    async def delete(self, object_name: str) -> None:
        """删除文件."""
        self._client.remove_object(self._bucket, object_name)

    async def get_presigned_url(self, object_name: str, expires: int = 7 * 24 * 3600) -> str:
        """生成预签名URL (默认7天有效)."""
        return self._client.presigned_get_object(
            bucket_name=self._bucket,
            object_name=object_name,
            expires=timedelta(seconds=expires),
        )

    async def file_exists(self, object_name: str) -> bool:
        """检查文件是否存在."""
        try:
            self._client.stat_object(self._bucket, object_name)
            return True
        except S3Error:
            return False


storage_service = StorageService()
