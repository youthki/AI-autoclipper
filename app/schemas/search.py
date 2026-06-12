"""搜索相关 Pydantic schemas."""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    video_id: int | None = Field(default=None, description="限定视频范围")
    top_k: int = Field(default=10, ge=1, le=50)
    audio_weight: float = Field(
        default=-1.0, ge=-1.0, le=1.0,
        description="音频/文本权重，-1 则使用 .env 默认值"
    )
    video_weight: float = Field(
        default=-1.0, ge=-1.0, le=1.0,
        description="视觉/画面权重，-1 则使用 .env 默认值"
    )
    use_llm_rerank: bool = Field(default=True, description="是否启用 LLM 重排序")


class SearchResult(BaseModel):
    video_id: int
    start_time: float
    end_time: float
    text: str = ""
    score: float
    text_score: float | None = None
    visual_score: float | None = None
    source: str = "text"  # "text" / "visual" / "both"


class SearchResponse(BaseModel):
    results: list[SearchResult]
    query: str
