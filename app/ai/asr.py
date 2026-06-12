"""ASR 语音转文字 Pipeline — 使用 DashScope 原生异步 API，音频经 MinIO 中转."""

import asyncio
import logging
import os
import tempfile
from io import BytesIO

import httpx

from app.config import settings
from app.utils.ffmpeg import extract_audio, _run_ffmpeg

logger = logging.getLogger(__name__)


class ASRPipeline:
    def __init__(self):
        self._api_key = settings._asr_api_key

    async def transcribe(self, video_path: str) -> list[dict]:
        """对视频执行 ASR（含 FFmpeg 音频提取），返回带时间轴的转录文本段列表."""
        from app.services.storage_service import storage_service

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            await extract_audio(video_path, audio_path)
            return await self._transcribe_audio_file(audio_path)
        finally:
            if os.path.exists(audio_path):
                os.unlink(audio_path)

    async def transcribe_from_audio(self, audio_path: str) -> list[dict]:
        """从已提取的音频文件执行 ASR（跳过 FFmpeg 提取），返回带时间轴的转录文本段列表."""
        return await self._transcribe_audio_file(audio_path)

    async def transcribe_from_bytes(self, audio_bytes: bytes, filename: str = "audio.wav") -> list[dict]:
        """从内存中的音频 bytes 直接执行 ASR，不写磁盘，不上传 MinIO 中转.

        仅当音频 > 25MB 时才落盘（DashScope 大文件需要分片）。
        """
        threshold = int(settings.audio_memory_threshold_mb * 1024 * 1024)
        if len(audio_bytes) > threshold:
            logger.info("音频 %.1fMB > %.0fMB，落盘分片处理",
                        len(audio_bytes) / (1024 * 1024), settings.audio_memory_threshold_mb)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                audio_path = f.name
            try:
                return await self._transcribe_large(audio_path)
            finally:
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
        else:
            return await self._transcribe_small(audio_bytes, filename)

    async def _transcribe_audio_file(self, audio_path: str) -> list[dict]:
        """上传音频到 MinIO → 下载字节 → DashScope ASR."""
        from app.services.storage_service import storage_service

        audio_object = f"asr_audio/{os.path.basename(audio_path)}"
        try:
            await storage_service.upload_file(audio_object, audio_path, "audio/wav")
            file_size = os.path.getsize(audio_path)

            # 从 MinIO 读取音频流，传给 DashScope
            audio_bytes = await storage_service.download(audio_object)

            if file_size > 25 * 1024 * 1024:
                segments = await self._transcribe_large(audio_path)
            else:
                segments = await self._transcribe_small(audio_bytes, audio_path)

            return segments
        finally:
            try:
                await storage_service.delete(audio_object)
            except Exception:
                pass

    async def _upload_and_get_url(self, audio_bytes: bytes, filename: str) -> str:
        """上传音频到 DashScope，获取文件公开下载 URL."""
        headers = {"Authorization": f"Bearer {self._api_key}"}

        async with httpx.AsyncClient(timeout=120.0) as client:
            # Step 1: 上传文件到 DashScope
            files = {"file": (os.path.basename(filename), BytesIO(audio_bytes), "audio/wav")}
            data = {"model": settings.asr_model}
            resp = await client.post(
                "https://dashscope.aliyuncs.com/api/v1/files",
                headers=headers,
                data=data,
                files=files,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"File upload failed: HTTP {resp.status_code}: {resp.text[:300]}")
            result = resp.json()
            uploaded = result.get("data", {}).get("uploaded_files", [])
            if not uploaded or not uploaded[0].get("file_id"):
                raise RuntimeError(f"No file_id in response: {result}")
            file_id = uploaded[0]["file_id"]

            # Step 2: 短暂等待后获取文件信息（含公开下载 URL）
            await asyncio.sleep(2)
            for attempt in range(3):
                resp2 = await client.get(
                    f"https://dashscope.aliyuncs.com/api/v1/files/{file_id}",
                    headers=headers,
                )
                if resp2.status_code == 200:
                    info = resp2.json()
                    file_url = info.get("data", {}).get("url")
                    if file_url:
                        return file_url
                    # 备用：构造下载 URL
                    return f"https://dashscope.aliyuncs.com/api/v1/files/{file_id}/download"
                elif resp2.status_code == 429:
                    await asyncio.sleep(2 ** attempt)
                else:
                    break

            # 如果获取失败，直接返回下载 URL
            return f"https://dashscope.aliyuncs.com/api/v1/files/{file_id}/download"

    async def _submit_task(self, file_url: str) -> str:
        """提交 ASR 任务，返回 task_id."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }

        body = {
            "model": settings.asr_model,
            "input": {"file_urls": [file_url]},
            "parameters": {
                "format": "wav",
                "sample_rate": 16000,
                "disfluency_removal_enabled": False,
            },
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                settings.asr_submit_url,
                headers=headers,
                json=body,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"ASR submit failed: HTTP {resp.status_code}: {resp.text[:300]}"
                )
            result = resp.json()
            task_id = result.get("output", {}).get("task_id")
            if not task_id:
                raise RuntimeError(f"No task_id in response: {result}")
            return task_id

    async def _poll_task(self, task_id: str, max_wait: int = 300) -> dict:
        """轮询任务结果，返回转录数据."""
        headers = {"Authorization": f"Bearer {self._api_key}"}

        async with httpx.AsyncClient(timeout=30.0) as client:
            for _ in range(max_wait):
                resp = await client.get(f"{settings.asr_task_url}/{task_id}", headers=headers)
                if resp.status_code != 200:
                    await asyncio.sleep(2)
                    continue

                result = resp.json()
                output = result.get("output", {})
                status = output.get("task_status", "")

                if status == "SUCCEEDED":
                    results = output.get("results", [])
                    if isinstance(results, list) and results:
                        r = results[0]
                        if "transcription_url" in r and "transcription" not in r:
                            logger.info("ASR: fetching transcription_url=%s", r["transcription_url"][:100])
                            tr_resp = await client.get(r["transcription_url"])
                            if tr_resp.status_code == 200:
                                tr_data = tr_resp.json()
                                logger.info("ASR: transcription_url response keys=%s", list(tr_data.keys()))
                                # 响应格式: {"transcripts": [{"sentences": [...]}]}
                                if "transcripts" in tr_data and tr_data["transcripts"]:
                                    r["transcription"] = tr_data["transcripts"][0]
                                elif "transcription" in tr_data:
                                    r["transcription"] = tr_data["transcription"]
                                else:
                                    r["transcription"] = tr_data
                        logger.info("ASR: result keys=%s, has_transcription=%s",
                                   list(r.keys()), "transcription" in r)
                        return r
                    return {}
                elif status in ("FAILED", "SUCCESS_WITH_NO_VALID_FRAGMENT"):
                    # 无有效语音内容，返回空
                    return {}
                else:
                    await asyncio.sleep(2)

        raise RuntimeError(f"ASR task {task_id} timed out after {max_wait}s")

    def _parse_result(self, result: dict) -> list[dict]:
        """解析 DashScope ASR 结果为统一格式."""
        logger.info("ASR _parse_result: keys=%s, full=%s",
                    list(result.keys()) if result else "EMPTY",
                    str(result)[:500])
        transcription = result.get("transcription", {})
        sentences = transcription.get("sentences", [])
        if not sentences:
            full_text = transcription.get("text", "")
            if full_text:
                return [{"start": 0.0, "end": 0.0, "text": full_text, "confidence": 0.9}]
            return []

        segments = []
        for sent in sentences:
            begin_ms = sent.get("begin_time", 0)
            end_ms = sent.get("end_time", 0)
            segments.append({
                "start": begin_ms / 1000.0,
                "end": end_ms / 1000.0,
                "text": sent.get("text", "").strip(),
                "confidence": 0.9,
            })
        return segments

    async def _transcribe_small(self, audio_bytes: bytes, audio_path: str) -> list[dict]:
        logger.info("ASR: uploading %d bytes to DashScope files...", len(audio_bytes))
        file_url = await self._upload_and_get_url(audio_bytes, audio_path)
        logger.info("ASR: file_url=%s", file_url[:80])
        task_id = await self._submit_task(file_url)
        logger.info("ASR: task_id=%s, polling...", task_id)
        result = await self._poll_task(task_id)
        logger.info("ASR: poll done, result keys=%s", list(result.keys()) if result else "EMPTY")
        segments = self._parse_result(result)
        logger.info("ASR: parsed %d segments", len(segments))
        return segments

    async def _transcribe_large(self, audio_path: str) -> list[dict]:
        segments = await self._split_audio(audio_path, segment_duration=30)
        tasks = [self._transcribe_small_file(seg) for seg in segments]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_segments = []
        time_offset = 0.0
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                continue
            for seg in result:
                seg["start"] += time_offset
                seg["end"] += time_offset
                all_segments.append(seg)
            time_offset += 30.0
        return all_segments

    async def _transcribe_small_file(self, audio_path: str) -> list[dict]:
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        return await self._transcribe_small(audio_bytes, audio_path)

    async def _split_audio(
        self, audio_path: str, segment_duration: int = 30
    ) -> list[str]:
        import glob
        output_pattern = audio_path.replace(".wav", "_part_%03d.wav")
        await _run_ffmpeg([
            "-i", audio_path,
            "-f", "segment",
            "-segment_time", str(segment_duration),
            "-c", "copy",
            output_pattern,
        ])
        return sorted(glob.glob(audio_path.replace(".wav", "_part_*.wav")))


asr_pipeline = ASRPipeline()
