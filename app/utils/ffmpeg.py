"""FFmpeg 工具封装：转码、裁剪、字幕生成、关键帧提取、音频提取."""

import asyncio
import logging
import os
import re
import subprocess
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)


async def _run_ffmpeg(args: list[str], loglevel: str = "error") -> tuple[int, str, str]:
    """异步执行 ffmpeg 命令（兼容 Windows ProactorEventLoop）."""
    cmd = [settings.ffmpeg_path, "-y", "-hide_banner", "-loglevel", loglevel] + args

    def _run():
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode or 0, proc.stdout, proc.stderr

    # 在线程池中运行，避免 Windows ProactorEventLoop subprocess 限制
    return await asyncio.to_thread(_run)


async def extract_audio(video_path: str, output_path: str) -> str:
    """提取音频为 16kHz mono WAV (ASR 用)."""
    code, _, stderr = await _run_ffmpeg([
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        output_path,
    ])
    if code != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {stderr}")
    return output_path


async def extract_all(
    video_path: str, audio_output: str, keyframe_dir: str, interval: int = 30
) -> tuple[float, str]:
    """一次 FFmpeg 调用同时：提取音频 + 提取关键帧 + 解析元数据 (duration, resolution).

    之前需要 3 次 FFmpeg 调用 (get_video_info + extract_audio + extract_keyframes)，
    现在合并为 1 次，视频文件只解码一遍。
    """

    os.makedirs(keyframe_dir, exist_ok=True)
    keyframe_pattern = os.path.join(keyframe_dir, "keyframe_%04d.jpg")

    code, stdout, stderr = await _run_ffmpeg([
        "-i", video_path,
        "-map", "0:a", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_output,
        "-map", "0:v", "-vf", f"fps=1/{interval}", "-qscale:v", "2", keyframe_pattern,
    ], loglevel="info")

    if code != 0:
        raise RuntimeError(f"FFmpeg extract_all failed: {stderr}")

    # 从 stderr 解析 duration 和 resolution
    duration = 0.0
    resolution = ""
    for line in stderr.split("\n"):
        if "Duration" in line:
            time_str = line.split("Duration: ")[1].split(",")[0].strip()
            h, m, s = time_str.split(":")
            duration = float(h) * 3600 + float(m) * 60 + float(s)
        if "Stream" in line and "Video" in line:
            m = re.search(r"(\d{3,4})x(\d{3,4})", line)
            if m:
                resolution = f"{m.group(1)}x{m.group(2)}"

    return duration, resolution


async def cut_clip(
    video_path: str, start: float, duration: float, output_path: str
) -> str:
    """裁剪视频片段."""
    code, _, stderr = await _run_ffmpeg([
        "-ss", str(start),
        "-i", video_path,
        "-t", str(duration),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-movflags", "+faststart",
        "-avoid_negative_ts", "make_zero",
        output_path,
    ])
    if code != 0:
        raise RuntimeError(f"FFmpeg clip cutting failed: {stderr}")
    return output_path


async def extract_keyframes(
    video_path: str, output_dir: str, interval: int = 30
) -> list[str]:
    """每隔 interval 秒提取一个关键帧，返回图片路径列表."""
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(output_dir, "keyframe_%04d.png")
    await _run_ffmpeg([
        "-i", video_path,
        "-vf", f"fps=1/{interval}",
        "-c:v", "png",
        pattern,
    ])
    return sorted(Path(output_dir).glob("keyframe_*.png"))


async def generate_subtitle(
    segments: list[dict], output_path: str, format: str = "srt"
) -> str:
    """根据转录文本段生成 SRT 字幕文件.

    segments: [{"start": float, "end": float, "text": str}, ...]
    """
    if format == "srt":
        content = _to_srt(segments)
    elif format == "vtt":
        content = _to_vtt(segments)
    else:
        content = _to_srt(segments)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path


def _to_srt(segments: list[dict]) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(
            f"{_format_time_srt(seg['start'])} --> {_format_time_srt(seg['end'])}"
        )
        lines.append(seg["text"])
        lines.append("")
    return "\n".join(lines)


def _to_vtt(segments: list[dict]) -> str:
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(segments, 1):
        lines.append(
            f"{_format_time_vtt(seg['start'])} --> {_format_time_vtt(seg['end'])}"
        )
        lines.append(seg["text"])
        lines.append("")
    return "\n".join(lines)


def _format_time_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_time_vtt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


async def get_video_info(video_path: str) -> tuple[float, str]:
    """获取视频时长(秒)和分辨率，一次 FFmpeg 调用同时解析."""
    code, stdout, stderr = await _run_ffmpeg([
        "-i", video_path,
        "-f", "null",
        "-",
    ], loglevel="info")
    duration = 0.0
    resolution = ""
    for line in stderr.split("\n"):
        if "Duration" in line:
            time_str = line.split("Duration: ")[1].split(",")[0].strip()
            h, m, s = time_str.split(":")
            duration = float(h) * 3600 + float(m) * 60 + float(s)
        if "Stream" in line and "Video" in line:
            m = re.search(r"(\d{3,4})x(\d{3,4})", line)
            if m:
                resolution = f"{m.group(1)}x{m.group(2)}"
    return duration, resolution



def _parse_metadata(stderr: str) -> tuple[float, str]:
    """从 FFmpeg stderr 解析视频时长和分辨率."""
    duration = 0.0
    resolution = ""
    for line in stderr.split("\n"):
        if "Duration" in line:
            time_str = line.split("Duration: ")[1].split(",")[0].strip()
            h, m, s = time_str.split(":")
            duration = float(h) * 3600 + float(m) * 60 + float(s)
        if "Stream" in line and "Video" in line:
            m = re.search(r"(\d{3,4})x(\d{3,4})", line)
            if m:
                resolution = f"{m.group(1)}x{m.group(2)}"
    return duration, resolution


async def extract_all_from_minio(
    minio_object: str, keyframe_dir: str = "", interval: int = 30
) -> tuple[float, str, bytes]:
    """从 MinIO 提取音频 WAV→内存 (一次 FFmpeg 调用，预签名 URL).

    音频 WAV 通过 stdout 捕获为 bytes 用于 ASR。
    元数据 (duration, resolution) 从 stderr 解析。
    不再提取关键帧 — 视频片段由 extract_video_segments_from_minio 单独处理。

    Returns: (duration, resolution, audio_wav_bytes)
    """
    from app.services.storage_service import storage_service

    presigned = await storage_service.get_presigned_url(minio_object)

    cmd = [
        settings.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "info",
        "-i", presigned,
        "-vn",
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-f", "wav", "pipe:1",
    ]

    def _run():
        proc = subprocess.run(cmd, capture_output=True)
        stderr_str = proc.stderr.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            tail = stderr_str[-2000:] if len(stderr_str) > 2000 else stderr_str
            raise RuntimeError(
                f"FFmpeg extract_all_from_minio failed (rc={proc.returncode}): {tail}"
            )
        duration, resolution = _parse_metadata(stderr_str)
        logger.info(f"duration={duration:.1f}s, resolution={resolution}, "
                    f"audio={len(proc.stdout):,} bytes")
        return duration, resolution, proc.stdout

    return await asyncio.to_thread(_run)


def build_segment_list(
    duration: float, segment_duration: float, interval: float,
) -> list[tuple[float, float, int]]:
    """生成片段时间范围列表 (不提取数据)."""
    segments = []
    idx = 0
    t = 0.0
    while t < duration:
        seg_end = min(t + segment_duration, duration)
        segments.append((t, seg_end, idx))
        idx += 1
        t += interval
    return segments


async def extract_single_segment(
    presigned_url: str, start: float, end: float,
) -> bytes | None:
    """提取单个视频片段到内存 (FFmpeg pipe:1 → bytes)."""
    cmd = [
        settings.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(start),
        "-i", presigned_url,
        "-t", str(end - start),
        "-an",
        "-vf", "scale='min(640,iw)':-2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
        "-threads", "2",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-f", "mp4", "pipe:1",
    ]

    def _run():
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            stderr_str = proc.stderr.decode("utf-8", errors="replace")
            logger.warning(f"FFmpeg segment extract failed: {stderr_str[-200:]}")
            return None
        return proc.stdout

    return await asyncio.to_thread(_run)


async def compress_segment(input_path: str, output_path: str) -> str:
    """压缩视频片段: libx264 crf=28 slow，用于体积>100MB的片段兜底."""
    code, _, stderr = await _run_ffmpeg([
        "-i", input_path,
        "-vcodec", "libx264",
        "-crf", "28",
        "-preset", "slow",
        output_path,
    ])
    if code != 0:
        raise RuntimeError(f"FFmpeg compress_segment failed: {stderr[-500:]}")
    return output_path


async def probe_video_duration(presigned_url: str) -> float:
    """探测视频时长."""
    rc, _, stderr = await _run_ffmpeg([
        "-i", presigned_url, "-f", "null", "-",
    ], loglevel="info")
    duration, _ = _parse_metadata(stderr) if rc == 0 else (0.0, "")
    if duration <= 0:
        raise RuntimeError(f"FFmpeg video probe failed: {stderr[-500:]}")
    return duration


async def cut_clip_from_minio(
    minio_object: str, start: float, duration: float
) -> bytes:
    """通过 MinIO 预签名 URL 让 FFmpeg 直接 HTTP 读取视频并裁剪。

    FFmpeg 支持 HTTP Range 请求 — 当 -ss 在 -i 之前时，FFmpeg 会发送
    Range 头只下载 seek 点附近的数据，不会拉取整个文件。
    输出纯视频（无音频轨），分片 MP4 写到 pipe:1，完全不落盘。
    """
    from app.services.storage_service import storage_service

    # MinIO 预签名 URL — FFmpeg 通过 HTTP 直接读取，支持 Range 请求
    presigned = await storage_service.get_presigned_url(minio_object)

    cmd = [
        settings.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(start),
        "-i", presigned,
        "-t", str(duration),
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-avoid_negative_ts", "make_zero",
        "-f", "mp4", "pipe:1",
    ]

    def _run():
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            stderr_str = proc.stderr.decode("utf-8", errors="replace")
            tail = stderr_str[-2000:] if len(stderr_str) > 2000 else stderr_str
            raise RuntimeError(
                f"FFmpeg cut_clip_from_minio failed (rc={proc.returncode}): {tail}"
            )
        logger.info(f"Clip (video-only): {len(proc.stdout):,} bytes")
        return proc.stdout

    return await asyncio.to_thread(_run)


async def extract_audio_from_minio(
    minio_object: str, start: float, duration: float
) -> bytes:
    """通过 MinIO 预签名 URL 从源视频提取音频 MP3 (HTTP Range, 不落盘)."""
    from app.services.storage_service import storage_service

    presigned = await storage_service.get_presigned_url(minio_object)

    cmd = [
        settings.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(start),
        "-i", presigned,
        "-t", str(duration),
        "-vn",
        "-acodec", "libmp3lame",
        "-q:a", "2",
        "-f", "mp3", "pipe:1",
    ]

    def _run():
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not proc.stdout:
            return None
        logger.info(f"Audio: {len(proc.stdout):,} bytes")
        return proc.stdout

    return await asyncio.to_thread(_run)
