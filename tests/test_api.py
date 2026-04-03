import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from pathlib import Path

from src.app import create_app


@pytest.fixture
def sample_novel_bytes():
    parts = [f"第{i}章 标题{i}\n\n{'内容' * 50}\n\n" for i in range(1, 6)]
    return "".join(parts).encode("utf-8")


@pytest_asyncio.fixture
async def client(tmp_path):
    app = create_app(data_dir=tmp_path / "data", db_path=tmp_path / "test.db")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_list_projects_empty(client):
    resp = await client.get("/api/projects")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_create_project(client, sample_novel_bytes):
    resp = await client.post(
        "/api/projects",
        data={"name": "测试小说"},
        files={"file": ("novel.txt", sample_novel_bytes, "text/plain")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "id" in data
    assert data["name"] == "测试小说"


@pytest.mark.asyncio
async def test_list_providers_empty(client):
    resp = await client.get("/api/providers")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_add_provider(client):
    resp = await client.post("/api/providers", json={
        "name": "OpenAI",
        "provider_type": "openai_compat",
        "api_key": "sk-test",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",
        "max_context_tokens": 128000,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "OpenAI"


@pytest.mark.asyncio
async def test_delete_provider(client):
    resp = await client.post("/api/providers", json={
        "name": "Test", "provider_type": "openai_compat",
        "api_key": "sk-x", "base_url": "", "model": "gpt-4o",
        "max_context_tokens": 128000,
    })
    pid = resp.json()["id"]
    del_resp = await client.delete(f"/api/providers/{pid}")
    assert del_resp.status_code == 200
    list_resp = await client.get("/api/providers")
    assert len(list_resp.json()) == 0


@pytest.mark.asyncio
async def test_get_project_detail(client, sample_novel_bytes):
    create_resp = await client.post(
        "/api/projects",
        data={"name": "测试"},
        files={"file": ("novel.txt", sample_novel_bytes, "text/plain")},
    )
    pid = create_resp.json()["id"]
    resp = await client.get(f"/api/projects/{pid}")
    assert resp.status_code == 200
    assert resp.json()["id"] == pid
