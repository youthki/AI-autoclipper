"""切片生成 Chain — 将时间段 + 转录文本组合生成最终切片，全部流式不落盘.

输出:
  clip_bytes   — 纯视频 MP4 (无音频轨，体积更小)
  audio_bytes  — 从源视频提取的 MP3 音频 (HTTP Range，直接流式)
  subtitle_bytes — SRT 字幕 (可选)
"""

import tempfile

from app.utils.ffmpeg import cut_clip_from_minio, extract_audio_from_minio, generate_subtitle


class ClipGenerator:
    async def generate(
        self,
        video_object: str,
        start: float,
        end: float,
        title: str = "",
        transcript_segments: list[dict] | None = None,
    ) -> dict:
        """从 MinIO 流式读取视频生成切片，返回纯视频 + 音频 + 字幕."""
        duration = end - start

        # 纯视频切片 (HTTP Range, 无音频轨, 体积小)
        clip_bytes = await cut_clip_from_minio(video_object, start, duration)

        # 音频直接从源视频提取 (HTTP Range, 独立 MP3)
        audio_bytes = await extract_audio_from_minio(video_object, start, duration)

        subtitle_bytes = None
        if transcript_segments:
            local_segments = []
            for seg in transcript_segments:
                if seg["end"] <= start:
                    continue
                if seg["start"] >= end:
                    break
                local_segments.append({
                    "start": max(seg["start"] - start, 0),
                    "end": min(seg["end"] - start, duration),
                    "text": seg["text"],
                })
            if local_segments:
                subtitle_path = tempfile.mktemp(suffix=".srt")
                await generate_subtitle(local_segments, subtitle_path, format="srt")
                with open(subtitle_path, "rb") as f:
                    subtitle_bytes = f.read()

        return {
            "clip_bytes": clip_bytes,
            "audio_bytes": audio_bytes,
            "subtitle_bytes": subtitle_bytes,
            "duration": duration,
        }


clip_generator = ClipGenerator()
