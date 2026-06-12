"""智能搜索 API 路由 (RAG) — 多模态搜索 + Qwen3-Rerank."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.schemas.search import SearchRequest, SearchResponse, SearchResult
from app.services.video_service import video_service
from app.ai.rag import rag_chain

router = APIRouter(prefix="/api/v1/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def search(request: SearchRequest, db: AsyncSession = Depends(get_db)):
    """多模态自然语言搜索 — 支持文本+视觉加权混合检索."""
    if not request.video_id:
        raise HTTPException(status_code=400, detail="请选择视频后再搜索")
    video = await video_service.get_video(db, request.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    audio_w = request.audio_weight if request.audio_weight >= 0 else settings.search_text_weight
    visual_w = request.video_weight if request.video_weight >= 0 else settings.search_visual_weight

    results = await rag_chain.search(
        query=request.query,
        video_id=request.video_id,
        top_k=request.top_k,
        audio_weight=audio_w,
        video_weight=visual_w,
        use_llm_rerank=request.use_llm_rerank,
    )

    # 按融合分数降序
    results.sort(key=lambda x: x["score"], reverse=True)

    search_results = []
    for r in results:
        search_results.append(SearchResult(
            video_id=r["video_id"],
            start_time=r.get("start_time", 0),
            end_time=r.get("end_time", 0),
            text=r.get("text", ""),
            score=r["score"],
            text_score=r.get("text_score"),
            visual_score=r.get("visual_score"),
            source=r["source"],
        ))

    return SearchResponse(results=search_results, query=request.query)


@router.get("/suggestions")
async def suggestions():
    return {
        "suggestions": [
            "搞笑片段", "精彩操作", "高能时刻",
            "聊天互动", "音乐表演", "教学讲解",
        ]
    }
