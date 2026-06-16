"""RAG 搜索链 — 语义 + BM25 关键词融合 → LLM 重排序."""

import json
import logging
import re

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from rank_bm25 import BM25Okapi

from app.ai.embeddings import embedding_service
from app.config import settings

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """中文以字为 token + 英文按空格分词，适合短关键词匹配."""
    tokens = []
    for char in text:
        if char.strip():
            if re.match(r'[一-鿿]', char):
                tokens.append(char)      # 中文字 → 单字 token
            elif char.isalnum():
                tokens.append(char.lower())
    # 补充: 英文连词保持完整
    en_words = re.findall(r'[a-zA-Z]{2,}', text)
    tokens.extend(w.lower() for w in en_words)
    return tokens

LLM_RERANK_PROMPT = """你是视频内容检索专家。根据用户的自然语言查询，对候选视频片段按相关度重排序。

每个候选片段包含:
- 序号 (index)
- 时间范围 (start-end)
- 融合分数 (score, 语义+关键词加权)
- 语义分 (semantic, 向量相似度)
- 关键词分 (keyword, 文本精确匹配)
- 文本内容

要求:
1. 根据查询意图判断哪些片段最相关
2. 综合考虑: 关键词是否命中、语义是否相关、时间位置是否合理
3. 返回 JSON: {"ranked": [{"index": 序号, "reason": "一句话理由", "score": 0.0~1.0 相关度}]}
4. 按相关度从高到低排列，不相关的不要放入
5. 只返回 JSON，不要其他内容"""


class RAGSearchChain:
    """语义 + BM25 关键词融合搜索 + LLM 重排序.

    Flow:
    1. 查询 → text-embedding-v3 → Milvus 语义搜索 (top_k*2)
    2. 对候选文本建 BM25 索引 → 关键词匹配分
    3. 加权融合: kw_weight * bm25 + (1-kw_weight) * semantic
    4. LLM 重排序（可选）→ top_k 返回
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
        keyword_weight: float | None = None,
        use_llm_rerank: bool = True,
    ) -> list[dict]:
        """混合搜索: 语义(embedding) + 关键词(BM25) 加权融合."""
        if keyword_weight is None:
            keyword_weight = settings.search_keyword_weight
        semantic_weight = 1.0 - keyword_weight

        # 1. 语义搜索 (扩大候选池)
        vecs = await embedding_service.embed_texts([query])
        query_vec = vecs[0] if vecs else None
        if not query_vec:
            return []

        candidates = await embedding_service.search_text(
            query_vec, video_id, top_k * 3
        )
        if not candidates:
            return []

        # 2. BM25 关键词匹配
        candidate_texts = [_tokenize(c.get("text", "")) for c in candidates]
        bm25 = BM25Okapi(candidate_texts)
        query_tokens = _tokenize(query)
        raw_scores = bm25.get_scores(query_tokens)

        # BM25 归一化到 0~1
        max_bm25 = max(raw_scores) if max(raw_scores) > 0 else 1.0
        norm_bm25 = [s / max_bm25 for s in raw_scores]

        # 3. 加权融合
        for i, c in enumerate(candidates):
            semantic = c["score"]  # 已在 embeddings 层归一化到 0~1
            keyword = norm_bm25[i]
            c["semantic_score"] = round(semantic, 4)
            c["keyword_score"] = round(keyword, 4)
            c["score"] = round(semantic_weight * semantic + keyword_weight * keyword, 4)

        logger.info("BM25 fusion: kw_w=%.2f sem_w=%.2f top_sem=%.3f top_kw=%.3f",
                    keyword_weight, semantic_weight,
                    max(c["semantic_score"] for c in candidates),
                    max(c["keyword_score"] for c in candidates))

        # 4. 过滤低分 + 排序
        min_score = settings.search_min_score
        candidates = [c for c in candidates if c["score"] >= min_score]

        if use_llm_rerank and candidates:
            candidates.sort(key=lambda x: x["score"], reverse=True)
            reranked = await self._llm_rerank(query, candidates[: top_k * 2], top_k)
            # LLM 重排序后也过滤
            reranked = [r for r in reranked if r["score"] >= min_score]
            return reranked[:top_k]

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
            parts.append(f"semantic={c.get('semantic_score', 0):.3f} keyword={c.get('keyword_score', 0):.3f}")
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
