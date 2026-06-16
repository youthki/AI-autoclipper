"""多模态 Embedding 服务 — 文本(text-embedding-v3) + 视觉(qwen3-vl-embedding).

两个独立模型、两个独立 Milvus Collection：
- text_segments  (1024-dim) ← text-embedding-v3 (OpenAI 兼容 API)
- video_segments  (2560-dim) ← qwen3-vl-embedding (DashScope 原生 API)
"""

import asyncio
import base64
import logging

import httpx
from pymilvus import MilvusClient, DataType

from app.config import settings

logger = logging.getLogger(__name__)

# ── 双维度 ──
TEXT_DIM = settings.embedding_dim       # text-embedding-v3: 1024
VISUAL_DIM = settings.vl_dim           # qwen3-vl-embedding: 2560

# DashScope 原生多模态 embedding 端点
VL_URL = settings.vl_base_url

TEXT_COLLECTION = "text_segments"
VISUAL_COLLECTION = "video_segments"

INDEX_PARAMS = {
    "index_type": "IVF_FLAT",
    "metric_type": "COSINE",
    "params": {"nlist": 128},
}
SEARCH_PARAMS = {
    "metric_type": "COSINE",
    "params": {"nprobe": 16},
}

# ── Collection Schema ──

_TEXT_FIELDS = [
    {"field_name": "id", "datatype": DataType.INT64, "is_primary": True, "auto_id": True},
    {"field_name": "video_id", "datatype": DataType.INT64},
    {"field_name": "segment_index", "datatype": DataType.INT64},
    {"field_name": "start_time", "datatype": DataType.FLOAT},
    {"field_name": "end_time", "datatype": DataType.FLOAT},
    {"field_name": "text", "datatype": DataType.VARCHAR, "max_length": 4096},
    {"field_name": "source_type", "datatype": DataType.VARCHAR, "max_length": 20},
    {"field_name": "embedding", "datatype": DataType.FLOAT_VECTOR, "dim": TEXT_DIM},
]

_VISUAL_FIELDS = [
    {"field_name": "id", "datatype": DataType.INT64, "is_primary": True, "auto_id": True},
    {"field_name": "video_id", "datatype": DataType.INT64},
    {"field_name": "segment_index", "datatype": DataType.INT64},
    {"field_name": "start_time", "datatype": DataType.FLOAT},
    {"field_name": "end_time", "datatype": DataType.FLOAT},
    {"field_name": "clip_path", "datatype": DataType.VARCHAR, "max_length": 512},
    {"field_name": "embedding", "datatype": DataType.FLOAT_VECTOR, "dim": VISUAL_DIM},
]

# Collection → 期望维度的映射
_EXPECTED_DIM = {TEXT_COLLECTION: TEXT_DIM, VISUAL_COLLECTION: VISUAL_DIM}


def _build_schema(client: MilvusClient, fields: list[dict]) -> object:
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    for f in fields:
        schema.add_field(**f)
    return schema


def _build_index(client: MilvusClient) -> object:
    idx = client.prepare_index_params()
    idx.add_index(field_name="embedding", **INDEX_PARAMS)
    return idx


class EmbeddingService:
    """双模型 Embedding: text-embedding-v3 (文本) + qwen3-vl-embedding (视觉)."""

    @property
    def text_batch_size(self) -> int:
        return settings.text_embedding_batch_size

    @property
    def embed_timeout(self) -> int:
        return settings.embedding_api_timeout

    def __init__(self):
        self._vl_key = settings._vl_api_key
        self._vl_model = settings.vl_model
        self._client: MilvusClient | None = None
        self._ready = False

    # ══ 文本 Embedding (text-embedding-v3, OpenAI 兼容) ══

    async def _embed_text_batch(self, texts: list[str]) -> list[list[float]]:
        """OpenAI 兼容 API: POST /embeddings (DashScope compatible-mode)."""
        body = {"model": settings.embedding_model, "input": texts}
        async with httpx.AsyncClient(timeout=self.embed_timeout) as client:
            resp = await client.post(
                f"{settings.embedding_base_url.rstrip('/')}/embeddings",
                headers={
                    "Authorization": f"Bearer {settings._embedding_api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            if resp.status_code >= 400:
                logger.error("Text embedding API error %d: %s", resp.status_code, resp.text[:500])
            resp.raise_for_status()
            data = resp.json()
        items = sorted(data["data"], key=lambda x: x["index"])
        return [e["embedding"] for e in items]

    async def embed_texts(
        self, texts: list[str], batch_size: int | None = None
    ) -> list[list[float]]:
        """批量文本向量化 → text-embedding-v3."""
        if not texts:
            return []
        if batch_size is None:
            batch_size = self.text_batch_size
        all_embeddings = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            all_embeddings.extend(await self._embed_text_batch(batch))
        return all_embeddings

    # ══ VL Embedding (qwen3-vl-embedding, DashScope 原生) ══

    async def _embed_vl_one(self, content: dict) -> list[float]:
        """发送单个内容到 VL embedding API."""
        async with httpx.AsyncClient(timeout=self.embed_timeout) as client:
            resp = await client.post(
                VL_URL,
                headers={
                    "Authorization": f"Bearer {self._vl_key}",
                    "Content-Type": "application/json",
                },
                json={"model": self._vl_model, "input": {"contents": [content]}},
            )
            resp.raise_for_status()
            data = resp.json()
        return data["output"]["embeddings"][0]["embedding"]

    async def embed_query_vl(self, text: str) -> list[float]:
        """查询文本 → VL 向量 (用于跨模态视觉搜索)."""
        return await self._embed_vl_one({"text": text})

    async def embed_video_b64(self, video_b64: str) -> list[float]:
        """视频 base64 → VL 向量."""
        return await self._embed_vl_one({"video": video_b64})

    # ══ Milvus 连接 ══

    async def connect_milvus(self) -> None:
        uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
        self._client = MilvusClient(uri=uri)

    async def ensure_collection(self) -> None:
        """创建或加载两个 Collection。维度变更时自动重建。"""
        if not self._client:
            return

        configs = [
            (TEXT_COLLECTION, _TEXT_FIELDS, "embedding"),
            (VISUAL_COLLECTION, _VISUAL_FIELDS, "embedding"),
        ]

        for name, fields, vector_field in configs:
            expected_dim = _EXPECTED_DIM.get(name)
            if self._client.has_collection(name):
                desc = self._client.describe_collection(name)
                existing_dim = None
                for f in desc.get("fields", []):
                    if f.get("name") == vector_field:
                        existing_dim = f.get("params", {}).get("dim")
                        break
                if existing_dim and existing_dim != expected_dim:
                    logger.warning(f"Collection '{name}' dim mismatch "
                                   f"(existing={existing_dim}, expected={expected_dim}), recreating...")
                    self._client.drop_collection(name)
                else:
                    self._client.load_collection(name)
                    continue

            schema = _build_schema(self._client, fields)
            index = _build_index(self._client)
            self._client.create_collection(
                collection_name=name, schema=schema, index_params=index,
            )
            self._client.load_collection(name)

        self._ready = True

    # ══ 就绪检查 ══

    async def _ensure_ready(self) -> None:
        if not self._ready or not self._client:
            try:
                await self.connect_milvus()
                await self.ensure_collection()
            except Exception as e:
                logger.warning(f"Milvus not ready: {e}")

    # ══ 插入: 文本向量 (text-embedding-v3) ══

    async def insert_transcripts(
        self, video_id: int, segments: list[dict], source_type: str = "asr"
    ) -> list[int]:
        """ASR 转录段 → text-embedding-v3 → text_segments (1024-dim)."""
        if not segments:
            return []
        await self._ensure_ready()
        if not self._ready:
            return []

        texts = [s["text"] for s in segments]
        embeddings = await self.embed_texts(texts)

        rows = []
        for i, s in enumerate(segments):
            rows.append({
                "video_id": video_id,
                "segment_index": s["segment_index"],
                "start_time": s.get("start", s.get("start_time", 0)),
                "end_time": s.get("end", s.get("end_time", 0)),
                "text": s["text"],
                "source_type": source_type,
                "embedding": embeddings[i],
            })

        result = self._client.insert(collection_name=TEXT_COLLECTION, data=rows)
        return result["ids"] if result else []

    # ══ 插入: 视频片段通过 qwen3-vl-flash 理解后向量化 ══

    async def insert_video_segments(
        self, video_id: int, presigned_url: str, segments: list[tuple[float, float, int]],
    ) -> list[int]:
        """流水线: FFmpeg提取 → qwen3-vl-flash理解 → text-embedding-v3 → text_segments."""
        if not segments:
            return []
        await self._ensure_ready()
        if not self._ready:
            return []

        import os
        import tempfile
        from dashscope import MultiModalConversation
        import dashscope

        dashscope.api_key = self._vl_key

        from app.utils.ffmpeg import extract_single_segment, compress_segment

        total = len(segments)
        max_conc = settings.embedding_max_concurrent
        max_bytes = settings.segment_max_size_mb * 1024 * 1024
        queue: asyncio.Queue = asyncio.Queue(maxsize=max_conc * 2)
        collected: list[tuple[int, str, float, float]] = []

        extracted = 0
        understood = 0
        lock = asyncio.Lock()

        VL_PROMPT = "描述该视频片段的画面内容，输出密集标签格式：场景、人物、动作、物体、氛围等。只输出标签文本，不要其他内容。"

        def _log_progress():
            return f"[vl-flash] 提取:{extracted}/{total} 理解:{understood}/{total} 队列:{queue.qsize()}"

        # —— FFmpeg 提取 + 大小检查 + 兜底压缩 ——
        async def _extract_all() -> None:
            nonlocal extracted
            ffmpeg_sem = asyncio.Semaphore(max_conc)

            async def _extract_one(s: float, e: float, i: int) -> None:
                nonlocal extracted
                async with ffmpeg_sem:
                    data = await extract_single_segment(presigned_url, s, e)
                    if data is None:
                        async with lock:
                            extracted += 1
                        return

                    # 大小检查 + 兜底压缩
                    if len(data) > max_bytes:
                        logger.info(f"[vl-flash] 片段{i}({s:.0f}-{e:.0f}s) "
                                    f"{len(data)/1024/1024:.1f}MB > {settings.segment_max_size_mb}MB, 压缩中...")
                        tmp_raw = tempfile.mktemp(suffix=".mp4")
                        tmp_compressed = tempfile.mktemp(suffix=".mp4")
                        with open(tmp_raw, "wb") as f:
                            f.write(data)
                        await compress_segment(tmp_raw, tmp_compressed)
                        compressed_sz = os.path.getsize(tmp_compressed)
                        os.unlink(tmp_raw)
                        if compressed_sz > max_bytes:
                            os.unlink(tmp_compressed)
                            raise RuntimeError(
                                f"视频片段{i}({s:.0f}-{e:.0f}s)压缩后仍为"
                                f"{compressed_sz/1024/1024:.1f}MB > {settings.segment_max_size_mb}MB，"
                                f"请减小 VIDEO_SEGMENT_DURATION (当前={settings.video_segment_duration}s)"
                            )
                        with open(tmp_compressed, "rb") as f:
                            data = f.read()
                        os.unlink(tmp_compressed)
                        logger.info(f"[vl-flash] 片段{i} 压缩完成: {compressed_sz/1024/1024:.1f}MB")

                    # 写入临时文件给 DashScope SDK
                    tmp_path = tempfile.mktemp(suffix=".mp4")
                    with open(tmp_path, "wb") as f:
                        f.write(data)
                    await queue.put((i, tmp_path, s, e))
                    async with lock:
                        extracted += 1
                        if extracted % 5 == 0 or extracted == total:
                            logger.info(_log_progress())

            logger.info(f"[vl-flash] 流水线: {total}段, {max_conc}并发")
            await asyncio.gather(*[_extract_one(s, e, i) for s, e, i in segments])
            for _ in range(max_conc):
                await queue.put(None)
            logger.info(f"[vl-flash] 提取完成: {total}/{total}")

        # —— VL Flash 理解 ——
        async def _understand_worker(worker_id: int) -> None:
            nonlocal understood
            while True:
                item = await queue.get()
                try:
                    if item is None:
                        return
                    i, tmp_path, s, e = item

                    response = MultiModalConversation.call(
                        model=settings.vl_flash_model,
                        messages=[{
                            "role": "user",
                            "content": [
                                {"video": tmp_path},
                                {"text": VL_PROMPT},
                            ]
                        }],
                        timeout=120,
                    )

                    label_text = ""
                    if response.status_code == 200:
                        content = response.output.choices[0].message.content
                        for part in content:
                            if "text" in part:
                                label_text += part["text"]
                    else:
                        logger.error(f"[vl-flash] 片段{i} API错误: code={response.code} msg={response.message}")
                        label_text = f"视频片段 {int(s)}s-{int(e)}s"

                    label_text = label_text.strip()
                    collected.append((i, label_text, s, e))

                    # 清理临时文件
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass

                    async with lock:
                        understood += 1
                        if understood % 5 == 0 or understood == total:
                            logger.info(_log_progress())
                except Exception as exc:
                    logger.error(f"[vl-flash] 片段理解失败: {exc}")
                finally:
                    queue.task_done()

        producer = asyncio.create_task(_extract_all())
        consumers = [asyncio.create_task(_understand_worker(i)) for i in range(max_conc)]
        await asyncio.gather(producer, *consumers)
        logger.info(f"[vl-flash] 视频理解完成: {len(collected)}/{total}")

        # —— 文本向量化 + 写入 Milvus ——
        collected.sort(key=lambda x: x[0])
        if not collected:
            return []

        label_texts = [label for _, label, _, _ in collected]
        embeddings = await self.embed_texts(label_texts)

        rows = []
        for (idx, label, start, end), emb in zip(collected, embeddings):
            rows.append({
                "video_id": video_id,
                "segment_index": idx,
                "start_time": start,
                "end_time": end,
                "text": label,
                "source_type": "visual",
                "embedding": emb,
            })

        logger.info(f"[vl-flash] 写入 Milvus: {len(rows)} 条 → {TEXT_COLLECTION}")
        result = self._client.insert(collection_name=TEXT_COLLECTION, data=rows)
        return result["ids"] if result else []

    # ══ 删除 ══

    async def delete_text_by_video(self, video_id: int) -> int:
        await self._ensure_ready()
        if not self._ready or not self._client:
            return 0
        try:
            result = self._client.delete(
                collection_name=TEXT_COLLECTION, filter=f"video_id == {video_id}")
            deleted = result.get("delete_count", 0) if result else 0
            logger.info(f"删除 text_segments: video_id={video_id}, {deleted} 条")
            return deleted
        except Exception as e:
            logger.warning(f"删除 text_segments 失败: {e}")
            return 0

    async def delete_visual_by_video(self, video_id: int) -> int:
        await self._ensure_ready()
        if not self._ready or not self._client:
            return 0
        try:
            result = self._client.delete(
                collection_name=VISUAL_COLLECTION, filter=f"video_id == {video_id}")
            deleted = result.get("delete_count", 0) if result else 0
            logger.info(f"删除 video_segments: video_id={video_id}, {deleted} 条")
            return deleted
        except Exception as e:
            logger.warning(f"删除 video_segments 失败: {e}")
            return 0

    # ══ 搜索 ══

    def _search_collection(
        self, collection: str, query_vec: list[float],
        video_id: int | None, top_k: int, output_fields: list[str],
    ) -> list[dict]:
        expr = f"video_id == {video_id}" if video_id is not None else None
        results = self._client.search(
            collection_name=collection,
            data=[query_vec],
            limit=top_k,
            filter=expr,
            output_fields=output_fields,
            search_params=SEARCH_PARAMS,
        )
        return [
            {field: hit["entity"].get(field) for field in output_fields}
            | {"score": hit["distance"]}
            for hit in results[0]
        ]

    async def search_text(
        self, query_vec: list[float], video_id: int | None = None, top_k: int = 10,
    ) -> list[dict]:
        """在 text_segments 中搜索 (query_vec 来自 text-embedding-v3, 1024-dim)."""
        await self._ensure_ready()
        if not self._ready:
            return []
        return self._search_collection(
            TEXT_COLLECTION, query_vec, video_id, top_k,
            ["video_id", "segment_index", "start_time", "end_time", "text", "source_type"],
        )

    async def search_visual(
        self, query_vec: list[float], video_id: int | None = None, top_k: int = 10,
    ) -> list[dict]:
        """在 video_segments 中搜索 (query_vec 来自 qwen3-vl-embedding, 2560-dim)."""
        await self._ensure_ready()
        if not self._ready:
            return []
        return self._search_collection(
            VISUAL_COLLECTION, query_vec, video_id, top_k,
            ["video_id", "segment_index", "start_time", "end_time", "clip_path"],
        )

    async def search_both(
        self,
        text_vec: list[float] | None,
        visual_vec: list[float] | None,
        video_id: int | None = None,
        text_weight: float = 0.5,
        visual_weight: float = 0.5,
        top_k: int = 10,
    ) -> list[dict]:
        """双路搜索 + 加权融合.

        text_vec  → text_segments  (text-embedding-v3,   1024-dim)
        visual_vec → video_segments (qwen3-vl-embedding, 2560-dim)
        """
        await self._ensure_ready()
        if not self._ready:
            return []

        text_hits = []
        visual_hits = []

        if text_vec and text_weight > 0:
            text_hits = await self.search_text(text_vec, video_id, top_k * 2)
        if visual_vec and visual_weight > 0:
            visual_hits = await self.search_visual(visual_vec, video_id, top_k * 2)

        logger.info("search_both: text=%d visual=%d tw=%.2f vw=%.2f",
                    len(text_hits), len(visual_hits), text_weight, visual_weight)

        # 构建 visual 时间窗口查找表
        visual_by_window: dict[tuple[int, float], dict] = {}
        for v in visual_hits:
            vid = v["video_id"]
            v_start = v.get("start_time", 0)
            for t_key in range(int(v_start), int(v.get("end_time", v_start + 5)) + 1, 5):
                visual_by_window[(vid, round(t_key, 1))] = v

        merged: list[dict] = []

        for t in text_hits:
            vid = t["video_id"]
            t_time = (t.get("start_time", 0) + t.get("end_time", 0)) / 2
            t_score = t["score"] * text_weight
            v_score = 0.0
            source = "text"
            visual_hit = None

            for window in [round(t_time + i / 10.0, 1) for i in range(-50, 51)]:
                v = visual_by_window.get((vid, window))
                if v:
                    v_score = v["score"] * visual_weight
                    visual_hit = v
                    source = "both"
                    break

            merged.append({
                "video_id": vid,
                "start_time": t.get("start_time", 0),
                "end_time": t.get("end_time", 0),
                "text": t.get("text", ""),
                "score": round(t_score + v_score, 4),
                "text_score": round(t["score"], 4),
                "visual_score": round(visual_hit["score"], 4) if visual_hit else None,
                "source": source,
                "segment_index": t.get("segment_index"),
                "frame_timestamp": visual_hit["start_time"] if visual_hit else None,
            })

        # 纯视觉命中
        merged_video_times = {(m["video_id"], round((m["start_time"] + m["end_time"]) / 2, 1))
                              for m in merged if m["source"] == "both"}
        for v in visual_hits:
            vid = v["video_id"]
            v_mid = round((v.get("start_time", 0) + v.get("end_time", 0)) / 2, 1)
            if (vid, v_mid) not in merged_video_times:
                merged.append({
                    "video_id": vid,
                    "start_time": v.get("start_time", 0),
                    "end_time": v.get("end_time", 0),
                    "text": "",
                    "score": round(v["score"] * visual_weight, 4),
                    "text_score": None,
                    "visual_score": round(v["score"], 4),
                    "source": "visual",
                    "frame_timestamp": v.get("start_time"),
                })

        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_k]


embedding_service = EmbeddingService()


async def re_index_video_embeddings(db, video_id: int) -> int:
    """兜底：对 embedding_id 为空的 transcript 重新向量化."""
    import sqlalchemy as sa
    from app.models.transcript import Transcript

    result = await db.execute(
        sa.select(Transcript)
        .where(
            Transcript.video_id == video_id,
            sa.or_(Transcript.embedding_id == "", Transcript.embedding_id.is_(None)),
        )
        .order_by(Transcript.segment_index)
    )
    missing = result.scalars().all()
    if not missing:
        return 0

    segments = [{"segment_index": t.segment_index, "text": t.text,
                 "start_time": t.start_time, "end_time": t.end_time} for t in missing]
    pks = await embedding_service.insert_transcripts(video_id, segments)

    for t, pk in zip(missing, pks):
        t.embedding_id = str(pk)
    await db.commit()
    return len(pks)
