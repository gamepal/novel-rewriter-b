import os
import tempfile
from pathlib import Path

import pytest
import pytest_asyncio


@pytest.fixture
def tmp_data_dir(tmp_path):
    """Temporary data directory for project files."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    return tmp_path


@pytest.fixture
def sample_novel_text():
    """A small sample novel with recognizable chapter markers."""
    chapters = []
    for i in range(1, 11):
        content = f"这是第{i}章的正文内容。" * 50
        chapters.append(f"第{i}章 测试章节{i}\n\n{content}\n\n")
    return "".join(chapters)


@pytest.fixture
def sample_novel_file(tmp_path, sample_novel_text):
    """Write sample novel to a temp file and return path."""
    p = tmp_path / "test_novel.txt"
    p.write_text(sample_novel_text, encoding="utf-8")
    return p
