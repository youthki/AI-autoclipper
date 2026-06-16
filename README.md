# 🎬 Video Clipper AI

> 直播/视频智能切片AI工具 — 上传视频，自动 ASR 转写 + 语义分析 + 高光检测 + 多模态检索，一键生成精彩切片。

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)

---

## ✨ 核心功能

| 功能 | 说明 |
|------|------|
| 🎙️ **ASR 语音转写** | 基于阿里云 DashScope Paraformer，自动将视频语音转为带时间轴的文本 |
| 🧠 **语义分析** | LLM 驱动的话题分割、关键词提取、情感峰值检测 |
| 🔥 **高光检测** | 融合 LLM 语义分析 + 关键词匹配，自动标记精彩片段 |
| 🔍 **混合搜索** | 语义向量 + BM25 关键词加权融合 + LLM 重排序，自然语言搜视频片段 |
| ✂️ **智能切片** | 流式切片生成（纯视频 MP4 + 音频 MP3 + SRT 字幕），全程不落盘 |
| 🎥 **在线播放** | FFmpeg 实时转码 H.264，浏览器直接播放 |

---

## 🏗️ 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Frontend (SPA)                         │
│                   Static Files on /                         │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    FastAPI Server                           │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────────┐ │
│  │ /videos  │ │  /clips  │ │ /search  │ │    /tasks     │ │
│  │  上传管理 │ │  切片生成 │ │ 智能搜索  │ │   任务管理     │ │
│  └──────────┘ └──────────┘ └──────────┘ └───────────────┘ │
└──┬──────────┬──────────┬──────────┬────────────────────────┘
   │          │          │          │
   ▼          ▼          ▼          ▼
┌──────┐ ┌──────┐ ┌────────┐ ┌──────────┐
│MySQL │ │Redis │ │ MinIO  │ │  Milvus  │
│ 元数据│ │任务队列│ │对象存储│ │ 向量检索 │
└──────┘ └──────┘ └────────┘ └──────────┘
```

### AI Pipeline

```
视频上传 → 音频提取 → ASR 转写 → 文本向量化(text-embedding-v3, 1024-dim)
                    → 视频片段提取 → qwen3-vl-flash 理解 → 标签文本向量化
                    → 语义分析(LLM) → 高光检测 → 完成
```

### 混合搜索流程

```
自然语言查询 → text-embedding-v3 向量化 → Milvus 语义搜索
                                         → BM25 关键词匹配
                                         → 加权融合(默认 3:7)
                                         → 过滤低分(默认<50%)
                                         → LLM 重排序 → Top-K 结果
```

---

## 🚀 快速开始

### 环境要求

- Python 3.12+
- Docker & Docker Compose
- FFmpeg（本地运行需要）

### 1. 克隆项目

```bash
git clone https://github.com/yourusername/video-clipper-ai.git
cd video-clipper-ai
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 API Key
```

关键配置项：

| 变量 | 说明 |
|------|------|
| `MYSQL_*` | MySQL 连接信息 |
| `REDIS_URL` | Redis 连接地址 |
| `MINIO_*` | MinIO 对象存储配置 |
| `MILVUS_HOST` / `MILVUS_PORT` | Milvus 向量数据库 |
| `ASR_API_KEY` | 阿里云 DashScope API Key（Paraformer ASR） |
| `LLM_API_KEY` / `LLM_BASE_URL` | LLM 配置（兼容 OpenAI 格式，支持 DeepSeek） |
| `EMBEDDING_API_KEY` | 文本 Embedding API Key（text-embedding-v3） |
| `VL_API_KEY` | DashScope API Key（VL Flash 视频理解复用） |
| `VL_FLASH_MODEL` | 视频理解模型（默认 qwen3-vl-flash） |
| `SEGMENT_MAX_SIZE_MB` | 视频片段最大体积(MB)，超过则压缩 |
| `SEARCH_KEYWORD_WEIGHT` | BM25 关键词权重（默认 0.7，语义=0.3） |
| `SEARCH_TOP_K` | 搜索返回最大条数（默认 10） |
| `SEARCH_MIN_SCORE` | 搜索最低分数阈值（默认 0.5） |
| `FFMPEG_PATH` | FFmpeg 可执行文件路径 |

### 3. 启动服务

**方式一：Docker Compose（推荐）**

```bash
cd docker
docker-compose up -d
```

这会启动所有服务：App、MySQL、Redis、MinIO、Milvus、Etcd。

**方式二：本地开发**

```bash
# 安装依赖
pip install -r requirements.txt

# 启动依赖服务（MySQL / Redis / MinIO / Milvus）
docker-compose -f docker/docker-compose.yml up -d mysql redis minio etcd milvus

# 启动应用
uvicorn app.main:app --reload --port 8000
```

### 4. 访问服务

| 服务 | 地址 |
|------|------|
| API 文档 (Swagger) | http://localhost:8000/docs |
| MinIO Console | http://localhost:9001 |
| 前端页面 | http://localhost:8000 |

---

## 📡 API 概览

### 视频管理

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/v1/videos/upload` | 上传视频 |
| `GET` | `/api/v1/videos` | 视频列表（分页） |
| `GET` | `/api/v1/videos/{id}` | 视频详情 |
| `DELETE` | `/api/v1/videos/{id}` | 删除视频及关联数据 |
| `GET` | `/api/v1/videos/{id}/stream` | 在线播放视频 |
| `GET` | `/api/v1/videos/{id}/audio` | 获取音频流 |
| `POST` | `/api/v1/videos/{id}/process` | 触发 AI 处理 |
| `GET` | `/api/v1/videos/{id}/transcript` | 获取转录文本 |
| `POST` | `/api/v1/videos/{id}/reprocess/text` | 重跑 ASR + 文本向量 |
| `POST` | `/api/v1/videos/{id}/reprocess/visual` | 重跑视觉向量 |

### 切片生成

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/v1/clips/generate` | 生成切片 |
| `GET` | `/api/v1/clips` | 切片列表 |
| `GET` | `/api/v1/clips/{id}` | 切片详情 |
| `GET` | `/api/v1/clips/{id}/stream` | 在线播放切片 |
| `GET` | `/api/v1/clips/{id}/download` | 下载切片 |
| `GET` | `/api/v1/clips/{id}/thumbnail` | 缩略图 |
| `GET` | `/api/v1/clips/{id}/audio` | 切片音频 |
| `GET` | `/api/v1/clips/{id}/subtitle` | 切片字幕 |
| `DELETE` | `/api/v1/clips/{id}` | 删除切片 |

### 智能搜索

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/v1/search` | 混合搜索（语义 + BM25 关键词） |
| `GET` | `/api/v1/search/suggestions` | 搜索建议 |

---

## 📁 项目结构

```
.
├── app/
│   ├── main.py                 # FastAPI 应用入口
│   ├── config.py               # 配置管理 (pydantic-settings)
│   ├── database.py             # 数据库引擎 & Session
│   ├── ai/                     # AI 核心模块
│   │   ├── asr.py              # ASR 语音转写 (DashScope Paraformer)
│   │   ├── analyzer.py         # 语义分析 (LLM Agent)
│   │   ├── embeddings.py       # 向量服务 (text-embedding-v3 + VL Flash)
│   │   ├── highlight.py        # 高光检测 Pipeline
│   │   ├── clipper.py          # 切片生成器 (流式)
│   │   └── rag.py              # RAG 搜索链 (语义+BM25融合 + 重排序)
│   ├── api/                    # API 路由
│   │   ├── videos.py           # 视频管理
│   │   ├── clips.py            # 切片管理
│   │   ├── search.py           # 智能搜索
│   │   └── tasks.py            # 任务管理
│   ├── models/                 # ORM 模型
│   │   ├── video.py            # 视频主表
│   │   ├── transcript.py       # 转录文本
│   │   ├── highlight.py        # 高光标记
│   │   ├── clip.py             # 切片
│   │   ├── subtitle.py         # 字幕
│   │   └── task.py             # 任务队列
│   ├── schemas/                # Pydantic 请求/响应模型
│   ├── services/               # 业务服务层
│   │   ├── video_service.py
│   │   ├── clip_service.py
│   │   ├── storage_service.py
│   │   └── cache_service.py
│   ├── utils/                  # 工具模块
│   │   └── ffmpeg.py           # FFmpeg 封装
│   └── worker/                 # 异步任务
│       ├── consumer.py         # Redis 队列消费者
│       └── processor.py        # 视频处理 Pipeline
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── .env.example                # 环境变量模板
├── requirements.txt
└── README.md
```

---

## 🧩 依赖服务

| 服务 | 用途 | 版本 |
|------|------|------|
| MySQL | 元数据存储（视频、切片、转录等） | 8.0 |
| Redis | 任务队列 & 缓存 | 7.x |
| MinIO | 视频/音频/切片对象存储 | latest |
| Milvus | 向量数据库（语义搜索） | 2.4 |
| Etcd | Milvus 元数据存储 | 3.5 |

### 外部 AI API

| API | 模型 | 用途 |
|-----|------|------|
| DashScope | Paraformer | ASR 语音转写 |
| DashScope | Qwen3-VL-Flash | 视频画面理解 → 标签文本 |
| DashScope | text-embedding-v3 | 文本向量化（1024-dim） |
| OpenAI 兼容 | DeepSeek-V4 | 语义分析 & 搜索重排序 |

---

## 🔧 常用命令

```bash
# 查看日志
docker-compose -f docker/docker-compose.yml logs -f app

# 重启应用
docker-compose -f docker/docker-compose.yml restart app

# 进入 Python 环境调试
python -c "from app.config import settings; print(settings.database_url)"

# 运行测试
pytest
```

---

## 🛠️ 技术特点

- **全流式处理**：上传、处理、切片生成全程流式，不落盘，低内存占用
- **异步架构**：FastAPI + asyncio + Redis 任务队列，高并发处理
- **视频理解**：qwen3-vl-flash 理解画面 → 密集标签文本 → text-embedding-v3 向量化
- **混合搜索**：语义向量 + BM25 关键词加权融合，精确匹配与语义理解兼顾
- **LLM 重排序**：搜索结果经 LLM 理解查询意图后重新打分，提升相关性
- **低分过滤**：低于阈值的搜索结果自动过滤，保证结果质量
- **优雅降级**：各服务独立连接，单一服务不可用时不影响其他功能
- **容器化部署**：Docker Compose 一键启动全部服务

---

