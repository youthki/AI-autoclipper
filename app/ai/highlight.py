"""高光检测 Pipeline — 融合 ASR、视觉、音频信号."""

from app.ai.analyzer import SemanticAnalyzer


class HighlightDetector:
    def __init__(self):
        self._analyzer = SemanticAnalyzer()

    async def detect(
        self,
        segments: list[dict],
        keyframe_paths: list[str] | None = None,
    ) -> list[dict]:
        highlights = []

        # 1. 语义分析
        analysis = await self._analyzer.analyze_transcript(segments)

        # 2. 情感峰值 → 高光
        for peak in analysis.get("sentiment_peaks", []):
            highlights.append({
                "start_time": peak["start"],
                "end_time": peak["end"],
                "marker_type": "llm_tagged",
                "confidence": 0.85,
                "reason": f"情感峰值: {peak['sentiment']}",
            })

        # 3. 关键词触发高光
        hot_keywords = {"精彩", "天秀", "太强了", "学到了", "果然", "笑死", "哈哈", "卧槽"}
        for seg in segments:
            text = seg["text"]
            for kw in hot_keywords:
                if kw in text:
                    highlights.append({
                        "start_time": seg["start"],
                        "end_time": seg["end"],
                        "marker_type": "asr_keyword",
                        "confidence": 0.7,
                        "reason": f"关键词匹配: '{kw}' -> '{text[:50]}...'",
                    })
                    break

        highlights.sort(key=lambda h: h["start_time"])
        return highlights


highlight_detector = HighlightDetector()
