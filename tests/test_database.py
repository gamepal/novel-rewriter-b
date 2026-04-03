import pytest
import pytest_asyncio
from pathlib import Path

from src.database import Database
from src.models import ProjectStage, ProviderType


@pytest_asyncio.fixture
async def db(tmp_path):
    database = Database(tmp_path / "test.db")
    await database.init()
    yield database
    await database.close()


@pytest.mark.asyncio
async def test_create_and_get_project(db):
    project_id = await db.create_project("测试小说", "/fake/path.txt")
    project = await db.get_project(project_id)
    assert project is not None
    assert project["name"] == "测试小说"
    assert project["stage"] == ProjectStage.CREATED.value


@pytest.mark.asyncio
async def test_list_projects(db):
    await db.create_project("小说A", "/a.txt")
    await db.create_project("小说B", "/b.txt")
    projects = await db.list_projects()
    assert len(projects) == 2


@pytest.mark.asyncio
async def test_update_project_stage(db):
    pid = await db.create_project("小说", "/a.txt")
    await db.update_project_stage(pid, ProjectStage.PARSING, "解析中")
    project = await db.get_project(pid)
    assert project["stage"] == ProjectStage.PARSING.value
    assert project["stage_progress"] == "解析中"


@pytest.mark.asyncio
async def test_provider_crud(db):
    await db.save_provider("OpenAI", ProviderType.OPENAI_COMPAT, "sk-test", "https://api.openai.com/v1", "gpt-4o", 128000)
    providers = await db.list_providers()
    assert len(providers) == 1
    assert providers[0]["name"] == "OpenAI"

    await db.delete_provider(providers[0]["id"])
    providers = await db.list_providers()
    assert len(providers) == 0


@pytest.mark.asyncio
async def test_update_project_meta(db):
    pid = await db.create_project("小说", "/a.txt")
    await db.update_project_meta(pid, total_chars=500000, original_chapters=200)
    project = await db.get_project(pid)
    assert project["total_chars"] == 500000
    assert project["original_chapters"] == 200


@pytest.mark.asyncio
async def test_update_rewritten_count(db):
    pid = await db.create_project("小说", "/a.txt")
    await db.update_rewritten_count(pid, 15)
    project = await db.get_project(pid)
    assert project["rewritten_chapters"] == 15


@pytest.mark.asyncio
async def test_delete_project(db):
    pid = await db.create_project("小说", "/a.txt")
    await db.delete_project(pid)
    project = await db.get_project(pid)
    assert project is None
