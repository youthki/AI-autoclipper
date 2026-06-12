import pytest
from app.utils.ffmpeg import _format_time_srt


@pytest.mark.asyncio
async def test_analyzer_format_transcript():
    from app.ai.analyzer import SemanticAnalyzer
    a = SemanticAnalyzer()
    segments = [
        {"segment_index": 0, "start": 0.0, "end": 5.0, "text": "Hello"},
        {"segment_index": 1, "start": 5.0, "end": 10.0, "text": "World"},
    ]
    result = a._format_transcript(segments)
    assert "[0][0.0s-5.0s] Hello" in result
    assert "[1][5.0s-10.0s] World" in result


def test_parse_indices_json():
    from app.ai.rag import RAGSearchChain
    chain = RAGSearchChain()
    result = chain._parse_indices('{"relevant_indices": [0, 3, 5]}', 10)
    assert result == [0, 3, 5]


def test_parse_indices_fallback():
    from app.ai.rag import RAGSearchChain
    chain = RAGSearchChain()
    result = chain._parse_indices("indices: 1, 2, 7", 10)
    assert result == [1, 2, 7]


def test_parse_indices_truncation():
    from app.ai.rag import RAGSearchChain
    chain = RAGSearchChain()
    result = chain._parse_indices('{"relevant_indices": [0, 1, 2, 3, 4, 5, 6]}', 10)
    assert len(result) == 5
