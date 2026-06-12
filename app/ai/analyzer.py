"""语义分析 Agent — 对转录文本进行关键词提取、话题分割、情感分析."""

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings


class SemanticAnalyzer:
    def __init__(self):
        self._llm = ChatOpenAI(
            api_key=settings._llm_api_key,
            base_url=settings._llm_base_url,
            model=settings.llm_model,
            temperature=0.3,
        )

    async def analyze_transcript(self, segments: list[dict]) -> dict:
        transcript_text = self._format_transcript(segments)
        if not transcript_text.strip():
            return {"topics": [], "keywords": [], "sentiment_peaks": [], "summary": ""}

        system = SystemMessage(content="""你是一个专业的视频内容分析师。分析给定的带时间戳的转录文本，输出 JSON。

输出的 JSON 格式:
{
  "topics": [{"name": "话题名", "start": 开始秒, "end": 结束秒}],
  "keywords": [{"word": "关键词", "count": 出现次数, "segments": [段落索引]}],
  "sentiment_peaks": [{"start": 开始秒, "end": 结束秒, "sentiment": "positive/negative/excited/funny"}],
  "summary": "整体内容一句话总结"
}
""")
        human = HumanMessage(content=transcript_text)
        resp = await self._llm.ainvoke([system, human])
        return self._parse_json(resp.content)

    def _format_transcript(self, segments: list[dict]) -> str:
        lines = []
        for seg in segments:
            timestamp = f"[{seg['start']:.1f}s-{seg['end']:.1f}s]"
            lines.append(f"[{seg.get('segment_index', 0)}]{timestamp} {seg['text']}")
        return "\n".join(lines)

    def _parse_json(self, content: str) -> dict:
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1]
            if content.endswith("```"):
                content = content[:-3]
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"topics": [], "keywords": [], "sentiment_peaks": [], "summary": content}


analyzer = SemanticAnalyzer()
