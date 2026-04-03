import os
import tempfile
from pathlib import Path

import pytest
import pytest_asyncio

from src.llm.base import LLMAdapter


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


class MockLLMAdapter(LLMAdapter):
    """Mock LLM that returns pre-configured responses."""

    def __init__(self, responses: list[str] | None = None):
        self._responses = responses or []
        self._call_index = 0
        self.calls: list[list[dict]] = []

    def set_responses(self, responses: list[str]):
        self._responses = responses
        self._call_index = 0

    async def chat(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
        self.calls.append(messages)
        if self._call_index < len(self._responses):
            response = self._responses[self._call_index]
            self._call_index += 1
            return response
        return "{}"


@pytest.fixture
def mock_llm():
    return MockLLMAdapter()
