"""应用配置管理，基于 pydantic-settings 加载环境变量."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # MySQL
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = "changeme"
    mysql_database: str = "video_clipper"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "videos"
    minio_secure: bool = False

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    # ── ASR 配置 ──
    asr_api_key: str = ""
    asr_base_url: str = "https://api.openai.com/v1"
    asr_model: str = "whisper-1"
    asr_submit_url: str = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription"
    asr_task_url: str = "https://dashscope.aliyuncs.com/api/v1/tasks"

    # ── LLM 配置 (语义分析 + RAG Rerank) ──
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # ── Qwen3-VL Embedding 配置 (多模态: 文本+图像 → 同一向量空间) ──
    # API: DashScope 原生多模态 embedding 端点
    vl_api_key: str = ""
    vl_base_url: str = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"
    vl_model: str = "qwen3-vl-embedding"
    vl_dim: int = 2560

    # ── Qwen3-VL Flash 视频理解配置 ──
    vl_flash_model: str = "qwen3-vl-flash"   # 视频理解模型 (输出文本标签)
    segment_max_size_mb: int = 100            # 视频片段最大体积(MB)，超过则压缩

    # ── 旧 Embedding 配置 (text-embedding-3-small, 保留兼容) ──
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # ── 兼容旧配置 (fallback，未被显式设置时生效) ──
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    @property
    def _vl_api_key(self) -> str:
        return self.vl_api_key or self.embedding_api_key or self.openai_api_key

    @property
    def _asr_api_key(self) -> str:
        return self.asr_api_key or self.openai_api_key

    @property
    def _asr_base_url(self) -> str:
        return self.asr_base_url

    @property
    def _llm_api_key(self) -> str:
        return self.llm_api_key or self.openai_api_key

    @property
    def _llm_base_url(self) -> str:
        return self.llm_base_url

    @property
    def _embedding_api_key(self) -> str:
        return self.embedding_api_key or self.openai_api_key

    @property
    def _embedding_base_url(self) -> str:
        return self.embedding_base_url

    # Video
    ffmpeg_path: str = "ffmpeg"
    max_video_size_mb: int = 2048
    video_segment_duration: float = 5.0
    video_segment_interval: float = 5.0   # 间隔=时长则无缝，间隔>时长则有遗漏
    embedding_max_concurrent: int = 5     # 视频 embedding API 最大并发数
    search_text_weight: float = 0.7       # 搜索默认文本权重 (语义匹配)
    search_visual_weight: float = 0.3     # 搜索默认视觉权重 (画面匹配)
    audio_memory_threshold_mb: float = 200.0  # 音频内存处理上限(MB)，超过则落盘
    text_embedding_batch_size: int = 6         # 文本向量化批量大小(DashScope限制≤10)
    embedding_api_timeout: int = 120           # Embedding API 超时(秒)

    @property
    def database_url(self) -> str:
        return (
            f"mysql+aiomysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"
        )

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
