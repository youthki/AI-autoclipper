"""RAG 搜索链 — 自然语言查询 → 双路向量检索 → LLM 重排序."""

import asyncio
import json
import logging

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.ai.embeddings import embedding_service
from app.config import settings

logger = logging.getLogger(__name__)

LLM_RERANK_PROMPT = """你是视频内容检索专家。根据用户的自然语言查询，对候选视频片段按相关度重排序。

每个候选片段包含:
- 序号 (index)
- 时间范围 (start-end)
- 来源 (text=语音转录文本匹配, visual=画面匹配, both=两者都有)
- 向量相似度 (score, 仅供参考)
- 语音转录文本 (如果有)

要求:
1. 根据查询意图判断哪些片段最相关
2. 综合考虑: 文本内容是否匹配、时间位置是否合理、画面匹配是否有意义
3. 返回 JSON: {"ranked": [{"index": 序号, "reason": "一句话理由", "score": 0.0~1.0 相关度}]}
4. 按相关度从高到低排列，不相关的不要放入
5. 只返回 JSON，不要其他内容"""


class RAGSearchChain:
    """多模态搜索 + LLM 重排序.

    Flow:
    1. 查询文本 → Qwen3-VL-Embedding → 查询向量
    2. 双路 Milvus 搜索 (text_segments + video_segments) → 加权融合
    3. LLM 重排序 → top_k 返回
    """

    def __init__(self):
        self._llm = ChatOpenAI(
            api_key=settings._llm_api_key,
            base_url=settings._llm_base_url,
            model=settings.llm_model,
            temperature=0.1,
        )

    async def search(
        self,
        query: str,
        video_id: int | None = None,
        top_k: int = 10,
        audio_weight: float = 0.5,
        video_weight: float = 0.5,
        use_llm_rerank: bool = True,
    ) -> list[dict]:
        # 1. 查询双模型向量化 (并行)
        text_vec = None
        visual_vec = None

        async def _embed_text():
            vecs = await embedding_service.embed_texts([query])
            return vecs[0] if vecs else None

        async def _embed_visual():
            return await embedding_service.embed_query_vl(query)

        tasks = []
        if audio_weight > 0:
            tasks.append(_embed_text())
        if video_weight > 0:
            tasks.append(_embed_visual())

        if not tasks:
            return []

        results = await asyncio.gather(*tasks)
        idx = 0
        if audio_weight > 0:
            text_vec = results[idx]
            idx += 1
        if video_weight > 0:
            visual_vec = results[idx]

        # 2. 双路搜索 + 加权融合
        candidates = await embedding_service.search_both(
            text_vec=text_vec,
            visual_vec=visual_vec,
            video_id=video_id,
            text_weight=audio_weight,
            visual_weight=video_weight,
            top_k=top_k * 2,
        )
        if not candidates:
            return []

        # 3. LLM 重排序（可选）
        if use_llm_rerank:
            reranked = await self._llm_rerank(query, candidates, top_k)
            return reranked

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]

    async def _llm_rerank(
        self, query: str, candidates: list[dict], top_k: int
    ) -> list[dict]:
        """LLM 重排序 — 理解查询意图+候选文本内容后重新打分排序."""

        # 构建候选描述
        lines = []
        for i, c in enumerate(candidates):
            parts = [f"[{i}] {c['start_time']:.0f}s-{c['end_time']:.0f}s"]
            parts.append(f"score={c['score']:.3f}")
            parts.append(f"source={c.get('source', 'unknown')}")
            if c.get("text"):
                parts.append(f"text=\"{c['text'][:200]}\"")
            lines.append(" | ".join(parts))

        human = HumanMessage(content=f"查询: {query}\n\n候选片段:\n" + "\n".join(lines))

        try:
            resp = await self._llm.ainvoke([SystemMessage(content=LLM_RERANK_PROMPT), human])
            ranked = self._parse_llm_response(resp.content, candidates, top_k)
            if ranked:
                return ranked
        except Exception as exc:
            logger.warning(f"LLM Rerank failed: {exc}, falling back to fusion scores")

        # 退回到融合分数排序
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]

    def _parse_llm_response(
        self, content: str, candidates: list[dict], top_k: int
    ) -> list[dict]:
        """解析 LLM 返回的 JSON 排序结果."""
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:-3]
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            logger.warning(f"LLM response not valid JSON: {content[:200]}")
            return []

        ranked_items = data.get("ranked", [])
        if not ranked_items:
            return []

        ranked = []
        seen = set()
        for item in ranked_items:
            idx = item.get("index", -1)
            if 0 <= idx < len(candidates) and idx not in seen:
                c = candidates[idx].copy()
                c["llm_score"] = item.get("score", c["score"])
                c["llm_reason"] = item.get("reason", "")
                seen.add(idx)
                ranked.append(c)
                if len(ranked) >= top_k:
                    break

        # 补齐
        if len(ranked) < top_k:
            for i, c in enumerate(candidates):
                if i not in seen:
                    ranked.append(c)
                    if len(ranked) >= top_k:
                        break

        return ranked[:top_k]


rag_chain = RAGSearchChain()
