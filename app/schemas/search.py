"""搜索相关 Pydantic schemas."""

from pydantic import BaseModel, Field

from app.config import settings


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    video_id: int | None = Field(default=None, description="限定视频范围")
    top_k: int = Field(default_factory=lambda: settings.search_top_k, ge=1, le=50)
    keyword_weight: float = Field(default=-1, ge=-1, le=1, description="关键词权重，-1=使用默认值")
    use_llm_rerank: bool = Field(default=True, description="是否启用 LLM 重排序")


class SearchResult(BaseModel):
    video_id: int
    start_time: float
    end_time: float
    text: str = ""
    score: float


class SearchResponse(BaseModel):
    results: list[SearchResult]
    query: str
