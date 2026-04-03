import json
import pytest
import pytest_asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.pipeline import Pipeline
from src.database import Database
from src.models import ProjectStage, ProviderType


def _chunk_summary_json() -> str:
    return json.dumps({
        "plot_events": ["事件1"],
        "characters": [{"name": "主角", "role": "主角", "first_appear": True, "actions": "冒险"}],
        "world_settings": ["设定1"],
        "foreshadowing": [],
        "emotional_arc": "平稳",
        "summary": "摘要",
    }, ensure_ascii=False)


def _structure_json() -> str:
    return json.dumps({
        "main_plot": "主线", "sub_plots": ["支线"],
        "character_profiles": [{"name": "主角", "description": "主角", "arc": "成长"}],
        "world_building": ["设定"], "key_turning_points": [],
        "writing_style": "朴实",
    }, ensure_ascii=False)


@pytest.fixture
def sample_novel(tmp_path):
    """Create a small 10-chapter novel."""
    parts = [f"第{i}章 标题{i}\n\n{'内容' * 100}\n\n" for i in range(1, 11)]
    path = tmp_path / "novel.txt"
    path.write_text("".join(parts), encoding="utf-8")
    return path


@pytest_asyncio.fixture
async def pipeline_setup(tmp_path, sample_novel, mock_llm):
    db = Database(tmp_path / "test.db")
    await db.init()
    data_dir = tmp_path / "data" / "projects"
    data_dir.mkdir(parents=True)
    pipeline = Pipeline(db=db, data_dir=data_dir)
    project_id = await db.create_project("测试", str(sample_novel))
    yield pipeline, project_id, mock_llm, db
    await db.close()


@pytest.mark.asyncio
async def test_pipeline_stage1_parsing(pipeline_setup):
    pipeline, project_id, mock_llm, db = pipeline_setup
    await pipeline.run_stage1_parse(project_id)
    project = await db.get_project(project_id)
    assert project["stage"] == ProjectStage.PARSING.value
    project_dir = pipeline._project_dir(project_id)
    assert (project_dir / "chapters_raw.json").exists()


@pytest.mark.asyncio
async def test_pipeline_creates_project_dir(pipeline_setup):
    pipeline, project_id, mock_llm, db = pipeline_setup
    await pipeline.run_stage1_parse(project_id)
    project_dir = pipeline._project_dir(project_id)
    assert project_dir.exists()
