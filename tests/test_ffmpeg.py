import pytest
from app.utils.ffmpeg import _format_time_srt, _to_srt

def test_format_time_srt():
    assert _format_time_srt(3661.5) == "01:01:01,500"
    assert _format_time_srt(0) == "00:00:00,000"

def test_to_srt():
    segments = [{"start": 0.0, "end": 5.0, "text": "Hello"}]
    result = _to_srt(segments)
    assert "00:00:00,000 --> 00:00:05,000" in result
    assert "Hello" in result
