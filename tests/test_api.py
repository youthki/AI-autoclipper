"""API 集成测试 (使用 httpx AsyncClient)."""

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from app.main import app


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_health_check(client: AsyncClient):
    resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "video-clipper"


@pytest.mark.asyncio
async def test_list_videos_empty(client: AsyncClient, mocker):
    mocker.patch("app.api.videos.video_service.list_videos", return_value=([], 0))
    resp = await client.get("/api/v1/videos")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 0
    assert data["items"] == []


@pytest.mark.asyncio
async def test_search_suggestions(client: AsyncClient):
    resp = await client.get("/api/v1/search/suggestions")
    assert resp.status_code == 200
    data = resp.json()
    assert "suggestions" in data
    assert len(data["suggestions"]) > 0


@pytest.mark.asyncio
async def test_get_video_not_found(client: AsyncClient, mocker):
    mocker.patch("app.api.videos.video_service.get_video", return_value=None)
    resp = await client.get("/api/v1/videos/99999")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_app_title():
    assert app.title == "Video Clipper AI"
    assert app.version == "0.1.0"


@pytest.mark.asyncio
async def test_routers_registered():
    route_paths = [r.path for r in app.routes]
    assert "/api/v1/health" in route_paths
    assert "/api/v1/videos" in route_paths or any(p.startswith("/api/v1/videos") for p in route_paths)
    assert "/api/v1/clips" in route_paths or any(p.startswith("/api/v1/clips") for p in route_paths)
    assert "/api/v1/search" in route_paths or any(p.startswith("/api/v1/search") for p in route_paths)
