# Novel Rewriter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a web-based tool that rewrites novels (up to 1M Chinese characters) into 60-chapter, ~66K-word condensed versions using LLM APIs, preserving plot structure, settings, and characters.

**Architecture:** Six-stage pipeline (parse → summarize → synthesize → outline → rewrite → merge) orchestrated by FastAPI backend with SQLite state tracking. Hierarchical summarization handles the context window limitation. Simple HTML/JS frontend communicates via REST + SSE.

**Tech Stack:** Python 3.11+, FastAPI, SQLite (aiosqlite), openai SDK, anthropic SDK, tiktoken, SSE (sse-starlette), pytest, httpx

---

## File Structure

```
novel_rewriter_b/
├── src/
│   ├── __init__.py
│   ├── app.py                    # FastAPI application factory + routes
│   ├── database.py               # SQLite schema, connection, CRUD
│   ├── models.py                 # Pydantic models for all data structures
│   ├── chapter_parser.py         # Stage 1: smart chapter detection & splitting
│   ├── chunker.py                # Stage 2: chunk chapters by token limit
│   ├── summarizer.py             # Stage 2+3: chunk summarization + structure synthesis
│   ├── outline_planner.py        # Stage 4: generate 60-chapter outline
│   ├── rewriter.py               # Stage 5: per-chapter rewriting + rolling summary
│   ├── merger.py                 # Stage 6: merge chapters to single TXT
│   ├── pipeline.py               # Orchestrates all 6 stages, manages state
│   ├── prompts.py                # All LLM prompt templates
│   └── llm/
│       ├── __init__.py           # Re-exports create_adapter()
│       ├── base.py               # Abstract LLMAdapter class
│       ├── openai_compat.py      # OpenAI-compatible adapter
│       └── anthropic_adapter.py  # Anthropic adapter
├── static/
│   ├── index.html                # Single-page HTML (all 3 views)
│   ├── style.css                 # Styles
│   └── app.js                    # Frontend logic + SSE client
├── tests/
│   ├── __init__.py
│   ├── conftest.py               # Shared fixtures (tmp dirs, mock LLM, test DB)
│   ├── test_chapter_parser.py
│   ├── test_chunker.py
│   ├── test_models.py
│   ├── test_database.py
│   ├── test_llm_adapters.py
│   ├── test_summarizer.py
│   ├── test_outline_planner.py
│   ├── test_rewriter.py
│   ├── test_merger.py
│   ├── test_pipeline.py
│   └── test_api.py
├── data/
│   └── projects/                 # Runtime project data (gitignored)
├── requirements.txt
└── run.py                        # Entry point: uvicorn runner
```

---

### Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `run.py`
- Create: `src/__init__.py`
- Create: `src/models.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `.gitignore`

- [ ] **Step 1: Create `.gitignore`**

```gitignore
__pycache__/
*.pyc
.pytest_cache/
data/projects/
*.db
.venv/
.env
```

- [ ] **Step 2: Create `requirements.txt`**

```
fastapi==0.115.12
uvicorn==0.34.2
sse-starlette==2.3.3
aiosqlite==0.21.0
openai==1.75.0
anthropic==0.49.0
tiktoken==0.9.0
pydantic==2.11.1
python-multipart==0.0.20
httpx==0.28.1
pytest==8.3.5
pytest-asyncio==0.26.0
```

- [ ] **Step 3: Create `src/__init__.py`**

```python
```

- [ ] **Step 4: Create `src/models.py` with all Pydantic models**

```python
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel


# --- Chapter Parser (Stage 1) ---

class RawChapter(BaseModel):
    index: int
    title: str
    content: str
    char_count: int


class ParseResult(BaseModel):
    total_chars: int
    chapters: list[RawChapter]


# --- Chunk Summarizer (Stage 2) ---

class CharacterInfo(BaseModel):
    name: str
    role: str
    first_appear: bool = False
    actions: str = ""


class ChunkSummary(BaseModel):
    chunk_index: int
    covered_chapters: list[int]
    plot_events: list[str]
    characters: list[CharacterInfo]
    world_settings: list[str]
    foreshadowing: list[str]
    emotional_arc: str
    summary: str


# --- Book Structure (Stage 3) ---

class CharacterProfile(BaseModel):
    name: str
    description: str
    arc: str


class TurningPoint(BaseModel):
    chapter_range: str
    event: str
    impact: str


class BookStructure(BaseModel):
    main_plot: str
    sub_plots: list[str]
    character_profiles: list[CharacterProfile]
    world_building: list[str]
    key_turning_points: list[TurningPoint]
    writing_style: str


# --- Outline (Stage 4) ---

class OutlineChapter(BaseModel):
    chapter: int
    title: str
    target_words: int
    source_chapters: list[int]
    plot_points: list[str]
    characters_involved: list[str]
    tone: str


class Outline(BaseModel):
    chapters: list[OutlineChapter]


# --- Rolling Summary (Stage 5) ---

class ChapterSummaryEntry(BaseModel):
    chapter: int
    summary: str


class RollingSummary(BaseModel):
    recent: list[ChapterSummaryEntry]
    compressed: str


# --- Project State ---

class ProjectStage(str, Enum):
    CREATED = "created"
    PARSING = "parsing"
    SUMMARIZING = "summarizing"
    SYNTHESIZING = "synthesizing"
    OUTLINING = "outlining"
    REWRITING = "rewriting"
    MERGING = "merging"
    COMPLETED = "completed"
    ERROR = "error"


class ProjectInfo(BaseModel):
    id: str
    name: str
    stage: ProjectStage
    stage_progress: str
    created_at: str
    total_chars: Optional[int] = None
    original_chapters: Optional[int] = None
    rewritten_chapters: int = 0


# --- LLM Provider ---

class ProviderType(str, Enum):
    OPENAI_COMPAT = "openai_compat"
    ANTHROPIC = "anthropic"


class ProviderConfig(BaseModel):
    id: Optional[int] = None
    name: str
    provider_type: ProviderType
    api_key: str
    base_url: str = ""
    model: str
    max_context_tokens: int = 128000


# --- API Request/Response ---

class CreateProjectRequest(BaseModel):
    name: str


class RewriteChapterRequest(BaseModel):
    chapter_number: int


class ProviderConfigRequest(BaseModel):
    name: str
    provider_type: ProviderType
    api_key: str
    base_url: str = ""
    model: str
    max_context_tokens: int = 128000
```

- [ ] **Step 5: Create `tests/__init__.py`**

```python
```

- [ ] **Step 6: Create `tests/conftest.py` with shared fixtures**

```python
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
```

- [ ] **Step 7: Create `tests/test_models.py` and run**

```python
from src.models import (
    RawChapter, ParseResult, ChunkSummary, BookStructure,
    OutlineChapter, Outline, ProjectStage, ProviderConfig, ProviderType,
)


def test_raw_chapter_creation():
    ch = RawChapter(index=0, title="第一章 测试", content="内容", char_count=2)
    assert ch.index == 0
    assert ch.char_count == 2


def test_parse_result():
    ch = RawChapter(index=0, title="第一章", content="x" * 100, char_count=100)
    result = ParseResult(total_chars=100, chapters=[ch])
    assert len(result.chapters) == 1


def test_project_stage_enum():
    assert ProjectStage.CREATED == "created"
    assert ProjectStage.REWRITING == "rewriting"


def test_provider_config():
    cfg = ProviderConfig(
        name="OpenAI",
        provider_type=ProviderType.OPENAI_COMPAT,
        api_key="sk-test",
        model="gpt-4o",
    )
    assert cfg.base_url == ""
    assert cfg.max_context_tokens == 128000


def test_outline_chapter():
    ch = OutlineChapter(
        chapter=1, title="开端", target_words=1100,
        source_chapters=[0, 1, 2], plot_points=["事件1"],
        characters_involved=["张三"], tone="平稳",
    )
    assert ch.chapter == 1
    assert len(ch.source_chapters) == 3
```

- [ ] **Step 8: Run tests**

Run: `cd E:/Project_Python/novel_rewriter_b && python -m pytest tests/test_models.py -v`
Expected: All 5 tests PASS

- [ ] **Step 9: Create `run.py`**

```python
import uvicorn

if __name__ == "__main__":
    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)
```

- [ ] **Step 10: Initialize git repo and commit**

```bash
cd E:/Project_Python/novel_rewriter_b
git init
git add .gitignore requirements.txt run.py src/__init__.py src/models.py tests/__init__.py tests/conftest.py tests/test_models.py
git commit -m "feat: project scaffolding with data models and test fixtures"
```

---

### Task 2: Database Layer

**Files:**
- Create: `src/database.py`
- Create: `tests/test_database.py`

- [ ] **Step 1: Write failing tests for database**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_database.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.database'`

- [ ] **Step 3: Implement `src/database.py`**

```python
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite

from src.models import ProjectStage, ProviderType

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    input_path TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'created',
    stage_progress TEXT NOT NULL DEFAULT '',
    total_chars INTEGER,
    original_chapters INTEGER,
    rewritten_chapters INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS providers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    provider_type TEXT NOT NULL,
    api_key TEXT NOT NULL,
    base_url TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL,
    max_context_tokens INTEGER NOT NULL DEFAULT 128000
);
"""


class Database:
    def __init__(self, db_path: str | Path):
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def init(self):
        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA)
        await self._conn.commit()

    async def close(self):
        if self._conn:
            await self._conn.close()

    # --- Projects ---

    async def create_project(self, name: str, input_path: str) -> str:
        project_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        await self._conn.execute(
            "INSERT INTO projects (id, name, input_path, created_at) VALUES (?, ?, ?, ?)",
            (project_id, name, input_path, now),
        )
        await self._conn.commit()
        return project_id

    async def get_project(self, project_id: str) -> dict | None:
        cursor = await self._conn.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def list_projects(self) -> list[dict]:
        cursor = await self._conn.execute(
            "SELECT * FROM projects ORDER BY created_at DESC"
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def update_project_stage(self, project_id: str, stage: ProjectStage, progress: str = ""):
        await self._conn.execute(
            "UPDATE projects SET stage = ?, stage_progress = ? WHERE id = ?",
            (stage.value, progress, project_id),
        )
        await self._conn.commit()

    async def update_project_meta(self, project_id: str, total_chars: int, original_chapters: int):
        await self._conn.execute(
            "UPDATE projects SET total_chars = ?, original_chapters = ? WHERE id = ?",
            (total_chars, original_chapters, project_id),
        )
        await self._conn.commit()

    async def update_rewritten_count(self, project_id: str, count: int):
        await self._conn.execute(
            "UPDATE projects SET rewritten_chapters = ? WHERE id = ?",
            (count, project_id),
        )
        await self._conn.commit()

    async def delete_project(self, project_id: str):
        await self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        await self._conn.commit()

    # --- Providers ---

    async def save_provider(
        self, name: str, provider_type: ProviderType, api_key: str,
        base_url: str, model: str, max_context_tokens: int,
    ) -> int:
        cursor = await self._conn.execute(
            "INSERT INTO providers (name, provider_type, api_key, base_url, model, max_context_tokens) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (name, provider_type.value, api_key, base_url, model, max_context_tokens),
        )
        await self._conn.commit()
        return cursor.lastrowid

    async def list_providers(self) -> list[dict]:
        cursor = await self._conn.execute("SELECT * FROM providers")
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_provider(self, provider_id: int) -> dict | None:
        cursor = await self._conn.execute(
            "SELECT * FROM providers WHERE id = ?", (provider_id,)
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def delete_provider(self, provider_id: int):
        await self._conn.execute("DELETE FROM providers WHERE id = ?", (provider_id,))
        await self._conn.commit()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_database.py -v`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/database.py tests/test_database.py
git commit -m "feat: SQLite database layer for projects and providers"
```

---

### Task 3: Chapter Parser (Stage 1)

**Files:**
- Create: `src/chapter_parser.py`
- Create: `tests/test_chapter_parser.py`

- [ ] **Step 1: Write failing tests**

```python
from src.chapter_parser import parse_chapters
from src.models import ParseResult


def test_parse_di_x_zhang_format():
    """Test '第X章' format with Chinese numerals."""
    text = (
        "第一章 初入江湖\n\n这是第一章内容。\n\n"
        "第二章 风云际会\n\n这是第二章内容。\n\n"
        "第三章 暗流涌动\n\n这是第三章内容。\n"
    )
    result = parse_chapters(text)
    assert isinstance(result, ParseResult)
    assert len(result.chapters) == 3
    assert result.chapters[0].title == "第一章 初入江湖"
    assert "第一章内容" in result.chapters[0].content


def test_parse_arabic_number_format():
    """Test '第1章' format with Arabic numerals."""
    text = (
        "第1章 开始\n\n内容一。\n\n"
        "第2章 发展\n\n内容二。\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2
    assert result.chapters[1].title == "第2章 发展"


def test_parse_chapter_english_format():
    """Test 'Chapter X' format."""
    text = (
        "Chapter 1 The Beginning\n\nContent one.\n\n"
        "Chapter 2 The Journey\n\nContent two.\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2


def test_parse_di_x_hui_format():
    """Test '第X回' format."""
    text = (
        "第一回 起始\n\n内容一。\n\n"
        "第二回 转折\n\n内容二。\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2


def test_parse_preamble_becomes_prologue():
    """Content before first chapter marker becomes prologue."""
    text = (
        "这是引言部分的内容。\n\n"
        "第一章 正文开始\n\n这是正文。\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2
    assert result.chapters[0].title == "序章"
    assert "引言" in result.chapters[0].content


def test_parse_fullwidth_numbers():
    """Test full-width number format like '第１章'."""
    text = (
        "第１章 标题一\n\n内容一。\n\n"
        "第２章 标题二\n\n内容二。\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2


def test_parse_char_count():
    """Each chapter has correct char_count."""
    text = "第一章 测试\n\n" + "字" * 100 + "\n\n" + "第二章 测试二\n\n" + "字" * 200 + "\n"
    result = parse_chapters(text)
    assert result.chapters[0].char_count == 100
    assert result.chapters[1].char_count == 200
    assert result.total_chars == 300


def test_parse_mixed_format_picks_most_common():
    """When multiple formats exist, pick the most common one."""
    parts = []
    for i in range(1, 21):
        parts.append(f"第{i}章 章节{i}\n\n内容{i}。\n\n")
    # Add a stray 'Chapter' heading — should be ignored as minority format
    parts.insert(5, "Chapter 99 Stray\n\nStray content.\n\n")
    text = "".join(parts)
    result = parse_chapters(text)
    assert len(result.chapters) == 20


def test_parse_empty_text():
    """Empty text returns empty result."""
    result = parse_chapters("")
    assert len(result.chapters) == 0
    assert result.total_chars == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_chapter_parser.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/chapter_parser.py`**

```python
from __future__ import annotations

import re
from src.models import RawChapter, ParseResult

# Chinese numeral mapping for detection
_CN_NUMS = "一二三四五六七八九十百千零〇两"

# Patterns ordered by priority — each returns (regex, format_name)
_PATTERNS = [
    # 第X章 (Chinese numerals)
    (re.compile(rf"^第[{_CN_NUMS}]+章\s*.*$", re.MULTILINE), "di_cn_zhang"),
    # 第X章 (Arabic numerals)
    (re.compile(r"^第\d+章\s*.*$", re.MULTILINE), "di_ar_zhang"),
    # 第X章 (Full-width numerals)
    (re.compile(r"^第[０-９]+章\s*.*$", re.MULTILINE), "di_fw_zhang"),
    # 第X回
    (re.compile(rf"^第[{_CN_NUMS}\d０-９]+回\s*.*$", re.MULTILINE), "di_hui"),
    # 第X节
    (re.compile(rf"^第[{_CN_NUMS}\d０-９]+节\s*.*$", re.MULTILINE), "di_jie"),
    # Chapter X
    (re.compile(r"^[Cc][Hh][Aa][Pp][Tt][Ee][Rr]\s+\d+\s*.*$", re.MULTILINE), "chapter_en"),
    # Bare number on its own line
    (re.compile(r"^\d{1,4}[\.、]?\s*$", re.MULTILINE), "bare_number"),
]


def _detect_best_pattern(text: str) -> re.Pattern | None:
    """Find the chapter heading pattern that appears most frequently."""
    best_pattern = None
    best_count = 0
    for pattern, _name in _PATTERNS:
        matches = pattern.findall(text)
        if len(matches) > best_count:
            best_count = len(matches)
            best_pattern = pattern
    if best_count < 2:
        return None
    return best_pattern


def parse_chapters(text: str) -> ParseResult:
    """Parse a novel text into chapters using smart heading detection."""
    if not text.strip():
        return ParseResult(total_chars=0, chapters=[])

    pattern = _detect_best_pattern(text)
    if pattern is None:
        # No recognizable chapter pattern — treat entire text as one chapter
        content = text.strip()
        if not content:
            return ParseResult(total_chars=0, chapters=[])
        ch = RawChapter(index=0, title="全文", content=content, char_count=len(content))
        return ParseResult(total_chars=len(content), chapters=[ch])

    # Find all heading positions
    matches = list(pattern.finditer(text))

    chapters: list[RawChapter] = []
    idx = 0

    # Handle preamble (content before first heading)
    first_start = matches[0].start()
    preamble = text[:first_start].strip()
    if preamble:
        chapters.append(RawChapter(
            index=idx, title="序章", content=preamble, char_count=len(preamble),
        ))
        idx += 1

    # Split by headings
    for i, match in enumerate(matches):
        title = match.group(0).strip()
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[content_start:content_end].strip()
        chapters.append(RawChapter(
            index=idx, title=title, content=content, char_count=len(content),
        ))
        idx += 1

    total = sum(ch.char_count for ch in chapters)
    return ParseResult(total_chars=total, chapters=chapters)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_chapter_parser.py -v`
Expected: All 9 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/chapter_parser.py tests/test_chapter_parser.py
git commit -m "feat: smart chapter parser with multi-format detection"
```

---

### Task 4: LLM Adapter Layer

**Files:**
- Create: `src/llm/__init__.py`
- Create: `src/llm/base.py`
- Create: `src/llm/openai_compat.py`
- Create: `src/llm/anthropic_adapter.py`
- Create: `tests/test_llm_adapters.py`

- [ ] **Step 1: Write failing tests**

```python
import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from src.llm.base import LLMAdapter
from src.llm.openai_compat import OpenAICompatAdapter
from src.llm.anthropic_adapter import AnthropicAdapter
from src.llm import create_adapter
from src.models import ProviderType


def test_base_adapter_is_abstract():
    with pytest.raises(TypeError):
        LLMAdapter()


@pytest.mark.asyncio
async def test_openai_compat_adapter_chat():
    adapter = OpenAICompatAdapter(api_key="sk-test", base_url="https://api.openai.com/v1", model="gpt-4o")
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "测试回复"
    with patch.object(adapter._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
        result = await adapter.chat(
            messages=[{"role": "user", "content": "你好"}],
            max_tokens=100,
            temperature=0.7,
        )
    assert result == "测试回复"


@pytest.mark.asyncio
async def test_anthropic_adapter_chat():
    adapter = AnthropicAdapter(api_key="sk-test", model="claude-sonnet-4-20250514")
    mock_response = MagicMock()
    mock_response.content = [MagicMock()]
    mock_response.content[0].text = "Claude回复"
    with patch.object(adapter._client.messages, "create", new_callable=AsyncMock, return_value=mock_response):
        result = await adapter.chat(
            messages=[{"role": "user", "content": "你好"}],
            max_tokens=100,
            temperature=0.7,
        )
    assert result == "Claude回复"


def test_create_adapter_openai():
    adapter = create_adapter(ProviderType.OPENAI_COMPAT, api_key="sk-test", base_url="https://api.openai.com/v1", model="gpt-4o")
    assert isinstance(adapter, OpenAICompatAdapter)


def test_create_adapter_anthropic():
    adapter = create_adapter(ProviderType.ANTHROPIC, api_key="sk-test", model="claude-sonnet-4-20250514")
    assert isinstance(adapter, AnthropicAdapter)


@pytest.mark.asyncio
async def test_openai_compat_adapter_chat_json():
    """Test chat_json parses JSON from response."""
    adapter = OpenAICompatAdapter(api_key="sk-test", base_url="https://api.openai.com/v1", model="gpt-4o")
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = '```json\n{"key": "value"}\n```'
    with patch.object(adapter._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
        result = await adapter.chat_json(
            messages=[{"role": "user", "content": "返回JSON"}],
            max_tokens=100,
            temperature=0.0,
        )
    assert result == {"key": "value"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_llm_adapters.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/llm/base.py`**

```python
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod


class LLMAdapter(ABC):
    @abstractmethod
    async def chat(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
        """Send messages and return the text response."""
        ...

    async def chat_json(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.0) -> dict:
        """Send messages and parse the response as JSON."""
        text = await self.chat(messages, max_tokens, temperature)
        # Strip markdown code fences if present
        text = text.strip()
        fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        return json.loads(text)
```

- [ ] **Step 4: Implement `src/llm/openai_compat.py`**

```python
from __future__ import annotations

import asyncio
import logging
from openai import AsyncOpenAI

from src.llm.base import LLMAdapter

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2


class OpenAICompatAdapter(LLMAdapter):
    def __init__(self, api_key: str, model: str, base_url: str = ""):
        self._model = model
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncOpenAI(**kwargs)

    async def chat(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
        last_error = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return response.choices[0].message.content
            except Exception as e:
                last_error = e
                delay = _RETRY_BASE_DELAY ** (attempt + 1)
                logger.warning(f"OpenAI API attempt {attempt + 1} failed: {e}, retrying in {delay}s")
                await asyncio.sleep(delay)
        raise last_error
```

- [ ] **Step 5: Implement `src/llm/anthropic_adapter.py`**

```python
from __future__ import annotations

import asyncio
import logging
from anthropic import AsyncAnthropic

from src.llm.base import LLMAdapter

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2


class AnthropicAdapter(LLMAdapter):
    def __init__(self, api_key: str, model: str):
        self._model = model
        self._client = AsyncAnthropic(api_key=api_key)

    async def chat(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
        # Anthropic requires system message to be separate
        system = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                chat_messages.append(msg)

        last_error = None
        for attempt in range(_MAX_RETRIES):
            try:
                kwargs = {
                    "model": self._model,
                    "messages": chat_messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if system:
                    kwargs["system"] = system
                response = await self._client.messages.create(**kwargs)
                return response.content[0].text
            except Exception as e:
                last_error = e
                delay = _RETRY_BASE_DELAY ** (attempt + 1)
                logger.warning(f"Anthropic API attempt {attempt + 1} failed: {e}, retrying in {delay}s")
                await asyncio.sleep(delay)
        raise last_error
```

- [ ] **Step 6: Implement `src/llm/__init__.py`**

```python
from src.llm.base import LLMAdapter
from src.llm.openai_compat import OpenAICompatAdapter
from src.llm.anthropic_adapter import AnthropicAdapter
from src.models import ProviderType


def create_adapter(provider_type: ProviderType, api_key: str, model: str, base_url: str = "") -> LLMAdapter:
    if provider_type == ProviderType.OPENAI_COMPAT:
        return OpenAICompatAdapter(api_key=api_key, model=model, base_url=base_url)
    elif provider_type == ProviderType.ANTHROPIC:
        return AnthropicAdapter(api_key=api_key, model=model)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `python -m pytest tests/test_llm_adapters.py -v`
Expected: All 6 tests PASS

- [ ] **Step 8: Commit**

```bash
git add src/llm/ tests/test_llm_adapters.py
git commit -m "feat: LLM adapter layer with OpenAI-compat and Anthropic support"
```

---

### Task 5: Token Chunker

**Files:**
- Create: `src/chunker.py`
- Create: `tests/test_chunker.py`

- [ ] **Step 1: Write failing tests**

```python
from src.chunker import chunk_chapters
from src.models import RawChapter


def _make_chapters(n: int, chars_each: int = 500) -> list[RawChapter]:
    return [
        RawChapter(index=i, title=f"第{i+1}章", content="字" * chars_each, char_count=chars_each)
        for i in range(n)
    ]


def test_single_chunk_when_small():
    """All chapters fit in one chunk."""
    chapters = _make_chapters(5, chars_each=100)
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000)
    assert len(chunks) == 1
    assert chunks[0] == list(range(5))


def test_multiple_chunks():
    """Chapters split across multiple chunks when exceeding token limit."""
    chapters = _make_chapters(20, chars_each=1000)
    # ~1.5 tokens per Chinese char, so 1000 chars ≈ 1500 tokens
    # 5000 token limit → ~3 chapters per chunk
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000)
    assert len(chunks) > 1
    # Every chapter index must appear in at least one chunk
    all_indices = set()
    for chunk in chunks:
        all_indices.update(chunk)
    assert all_indices == set(range(20))


def test_overlap_between_chunks():
    """Adjacent chunks share overlapping chapters."""
    chapters = _make_chapters(20, chars_each=1000)
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000, overlap=2)
    for i in range(1, len(chunks)):
        prev_tail = set(chunks[i - 1][-2:])
        curr_head = set(chunks[i][:2])
        assert len(prev_tail & curr_head) > 0, f"No overlap between chunk {i-1} and {i}"


def test_empty_chapters():
    chunks = chunk_chapters([], max_tokens_per_chunk=5000)
    assert chunks == []


def test_single_huge_chapter():
    """A single chapter that's very large ends up in its own chunk."""
    chapters = _make_chapters(1, chars_each=100000)
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000)
    assert len(chunks) == 1
    assert chunks[0] == [0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_chunker.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/chunker.py`**

```python
from __future__ import annotations

from src.models import RawChapter

# Approximate tokens-per-Chinese-character ratio
_TOKENS_PER_CHAR = 1.5


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: Chinese chars ~1.5 tokens each."""
    return int(len(text) * _TOKENS_PER_CHAR)


def chunk_chapters(
    chapters: list[RawChapter],
    max_tokens_per_chunk: int,
    overlap: int = 2,
) -> list[list[int]]:
    """
    Group chapter indices into chunks that fit within the token limit.
    Returns list of lists of chapter indices. Adjacent chunks overlap by `overlap` chapters.
    """
    if not chapters:
        return []

    chunks: list[list[int]] = []
    current_chunk: list[int] = []
    current_tokens = 0

    i = 0
    while i < len(chapters):
        ch = chapters[i]
        ch_tokens = _estimate_tokens(ch.content)

        if current_chunk and current_tokens + ch_tokens > max_tokens_per_chunk:
            # Save current chunk
            chunks.append(current_chunk)
            # Start new chunk with overlap
            overlap_start = max(0, len(current_chunk) - overlap)
            overlap_indices = current_chunk[overlap_start:]
            current_chunk = list(overlap_indices)
            current_tokens = sum(
                _estimate_tokens(chapters[idx].content) for idx in current_chunk
            )
            # Don't increment i — re-evaluate this chapter in new chunk
            continue

        current_chunk.append(ch.index)
        current_tokens += ch_tokens
        i += 1

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_chunker.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/chunker.py tests/test_chunker.py
git commit -m "feat: token-aware chapter chunker with overlap support"
```

---

### Task 6: Prompt Templates

**Files:**
- Create: `src/prompts.py`
- Modify: `tests/conftest.py` (add mock LLM fixture)

- [ ] **Step 1: Create `src/prompts.py`**

```python
from __future__ import annotations

import json
from src.models import ChunkSummary, BookStructure, OutlineChapter, RollingSummary


def chunk_summary_prompt(chunk_text: str, chapter_titles: list[str]) -> list[dict]:
    """Prompt for Stage 2: extract structured summary from a chunk of chapters."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的文学分析师。你的任务是对小说片段进行结构化摘要提取。"
                "请严格按照要求的 JSON 格式输出。不要输出任何额外的解释文字。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是小说的一个片段，包含以下章节：{', '.join(chapter_titles)}\n\n"
                f"--- 小说片段 ---\n{chunk_text}\n--- 片段结束 ---\n\n"
                "请提取以下结构化信息，以 JSON 格式输出：\n"
                "{\n"
                '  "plot_events": ["事件1描述", "事件2描述", ...],\n'
                '  "characters": [{"name": "角色名", "role": "角色定位", "first_appear": true/false, "actions": "主要行为"}],\n'
                '  "world_settings": ["设定1", "设定2", ...],\n'
                '  "foreshadowing": ["伏笔1", "伏笔2", ...],\n'
                '  "emotional_arc": "情感走向描述",\n'
                '  "summary": "300字以内的段落摘要"\n'
                "}"
            ),
        },
    ]


def structure_synthesis_prompt(summaries_text: str) -> list[dict]:
    """Prompt for Stage 3: synthesize chunk summaries into book structure."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的文学结构分析师。你的任务是将多个章节摘要合成为一份完整的全书结构文档。"
                "请严格按照要求的 JSON 格式输出。不要输出任何额外的解释文字。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是小说各部分的结构化摘要：\n\n{summaries_text}\n\n"
                "请合成为一份全书结构文档，以 JSON 格式输出：\n"
                "{\n"
                '  "main_plot": "主线剧情概述（500字以内）",\n'
                '  "sub_plots": ["支线1概述", "支线2概述", ...],\n'
                '  "character_profiles": [{"name": "角色名", "description": "角色描述", "arc": "角色成长弧线"}],\n'
                '  "world_building": ["核心设定1", "核心设定2", ...],\n'
                '  "key_turning_points": [{"chapter_range": "章节范围", "event": "事件", "impact": "影响"}],\n'
                '  "writing_style": "原文的写作风格特征描述"\n'
                "}"
            ),
        },
    ]


def merge_summaries_prompt(summaries_text: str) -> list[dict]:
    """Prompt for intermediate merging when summaries are too large."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的文学分析师。请将以下多个章节摘要合并为一份更精炼的综合摘要。"
                "保留所有关键剧情事件、人物信息、设定和伏笔。以 JSON 格式输出。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是需要合并的摘要：\n\n{summaries_text}\n\n"
                "请合并为一份综合摘要，以 JSON 格式输出：\n"
                "{\n"
                '  "plot_events": ["事件1", ...],\n'
                '  "characters": [{"name": "角色名", "role": "角色定位", "first_appear": false, "actions": "主要行为"}],\n'
                '  "world_settings": ["设定1", ...],\n'
                '  "foreshadowing": ["伏笔1", ...],\n'
                '  "emotional_arc": "整体情感走向",\n'
                '  "summary": "500字以内的综合摘要"\n'
                "}"
            ),
        },
    ]


def outline_prompt(structure_json: str) -> list[dict]:
    """Prompt for Stage 4: generate 60-chapter outline."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的小说编辑。你的任务是基于全书结构，规划一个60章的改写大纲。"
                "每章目标约1100字，总计约66000字。"
                "改写是真正的重写，不是简单缩减。要保持剧情完整、人物弧线清晰。"
                "前期铺设可以压缩较多章节，高潮和转折处要保留更多细节。"
                "请严格以 JSON 格式输出。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是全书结构分析：\n\n{structure_json}\n\n"
                "请生成60章的改写大纲，以 JSON 格式输出：\n"
                '{"chapters": [\n'
                "  {\n"
                '    "chapter": 1,\n'
                '    "title": "章节标题",\n'
                '    "target_words": 1100,\n'
                '    "source_chapters": [0, 1, 2],\n'
                '    "plot_points": ["要覆盖的剧情点"],\n'
                '    "characters_involved": ["角色名"],\n'
                '    "tone": "章节基调"\n'
                "  },\n"
                "  ...\n"
                "]}"
            ),
        },
    ]


def rewrite_chapter_prompt(
    outline_chapter: OutlineChapter,
    source_text: str,
    book_settings: str,
    rolling_summary: RollingSummary | None,
    writing_style: str,
) -> list[dict]:
    """Prompt for Stage 5: rewrite a single chapter."""
    summary_section = ""
    if rolling_summary:
        recent_text = "\n".join(
            f"第{e.chapter}章：{e.summary}" for e in rolling_summary.recent
        )
        summary_section = (
            f"【前文压缩摘要】\n{rolling_summary.compressed}\n\n"
            f"【最近章节摘要】\n{recent_text}\n\n"
        )

    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的小说作家。你的任务是基于原文和大纲，重新创作一个章节。\n"
                "要求：\n"
                "1. 这是重写，不是删减或微调。用你自己的语言重新叙述故事。\n"
                f"2. 字数要求：约{outline_chapter.target_words}字（允许±10%偏差）。\n"
                f"3. 保持原文的写作风格：{writing_style}\n"
                "4. 保持人物性格和说话方式的一致性。\n"
                "5. 直接输出章节正文，不要包含章节标题，不要输出任何解释。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"【全书设定】\n{book_settings}\n\n"
                f"{summary_section}"
                f"【本章大纲】\n"
                f"标题：{outline_chapter.title}\n"
                f"要覆盖的剧情点：{', '.join(outline_chapter.plot_points)}\n"
                f"涉及角色：{', '.join(outline_chapter.characters_involved)}\n"
                f"基调：{outline_chapter.tone}\n\n"
                f"【对应的原文内容】\n{source_text}\n\n"
                f"请基于以上信息，重写本章（约{outline_chapter.target_words}字）："
            ),
        },
    ]


def chapter_summary_prompt(chapter_text: str, chapter_number: int) -> list[dict]:
    """Prompt to generate a brief summary of a rewritten chapter for rolling context."""
    return [
        {
            "role": "system",
            "content": "请用100-200字概括以下章节的主要内容。直接输出摘要，不要任何前缀或解释。",
        },
        {
            "role": "user",
            "content": f"第{chapter_number}章：\n\n{chapter_text}",
        },
    ]


def compress_summaries_prompt(summaries: list[dict]) -> list[dict]:
    """Prompt to compress older chapter summaries into a condensed paragraph."""
    text = "\n".join(f"第{s['chapter']}章：{s['summary']}" for s in summaries)
    return [
        {
            "role": "system",
            "content": "请将以下多个章节摘要压缩为一段500字以内的综合概述。保留关键剧情和人物发展。直接输出，不要前缀。",
        },
        {
            "role": "user",
            "content": text,
        },
    ]
```

- [ ] **Step 2: Add mock LLM fixture to `tests/conftest.py`**

Append to the existing file:

```python
from src.llm.base import LLMAdapter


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
```

- [ ] **Step 3: Commit**

```bash
git add src/prompts.py tests/conftest.py
git commit -m "feat: LLM prompt templates and mock LLM fixture"
```

---

### Task 7: Summarizer (Stages 2 + 3)

**Files:**
- Create: `src/summarizer.py`
- Create: `tests/test_summarizer.py`

- [ ] **Step 1: Write failing tests**

```python
import json
import pytest

from src.summarizer import create_chunk_summaries, synthesize_book_structure
from src.models import RawChapter, ChunkSummary, BookStructure


def _make_chapters(n: int) -> list[RawChapter]:
    return [
        RawChapter(index=i, title=f"第{i+1}章", content=f"章节{i+1}的内容" * 20, char_count=200)
        for i in range(n)
    ]


def _chunk_summary_json(chunk_index: int, covered: list[int]) -> str:
    return json.dumps({
        "plot_events": [f"事件{chunk_index}"],
        "characters": [{"name": "张三", "role": "主角", "first_appear": chunk_index == 0, "actions": "行动"}],
        "world_settings": [f"设定{chunk_index}"],
        "foreshadowing": [],
        "emotional_arc": "平稳",
        "summary": f"第{chunk_index}块摘要",
    }, ensure_ascii=False)


def _book_structure_json() -> str:
    return json.dumps({
        "main_plot": "主线剧情",
        "sub_plots": ["支线1"],
        "character_profiles": [{"name": "张三", "description": "主角", "arc": "成长"}],
        "world_building": ["设定1"],
        "key_turning_points": [{"chapter_range": "1-5", "event": "转折", "impact": "重大"}],
        "writing_style": "朴实",
    }, ensure_ascii=False)


@pytest.mark.asyncio
async def test_create_chunk_summaries(mock_llm):
    chapters = _make_chapters(10)
    chunks = [[0, 1, 2, 3, 4], [3, 4, 5, 6, 7], [6, 7, 8, 9]]
    # Prepare one response per chunk
    mock_llm.set_responses([
        _chunk_summary_json(0, chunks[0]),
        _chunk_summary_json(1, chunks[1]),
        _chunk_summary_json(2, chunks[2]),
    ])
    summaries = await create_chunk_summaries(mock_llm, chapters, chunks)
    assert len(summaries) == 3
    assert isinstance(summaries[0], ChunkSummary)
    assert summaries[0].chunk_index == 0
    assert len(mock_llm.calls) == 3


@pytest.mark.asyncio
async def test_synthesize_book_structure(mock_llm):
    summaries = [
        ChunkSummary(
            chunk_index=0, covered_chapters=[0, 1],
            plot_events=["事件1"], characters=[], world_settings=[],
            foreshadowing=[], emotional_arc="平稳", summary="摘要",
        )
    ]
    mock_llm.set_responses([_book_structure_json()])
    structure = await synthesize_book_structure(mock_llm, summaries, max_tokens=100000)
    assert isinstance(structure, BookStructure)
    assert structure.main_plot == "主线剧情"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_summarizer.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/summarizer.py`**

```python
from __future__ import annotations

import json
import logging

from src.llm.base import LLMAdapter
from src.models import RawChapter, ChunkSummary, BookStructure, CharacterInfo
from src.prompts import chunk_summary_prompt, structure_synthesis_prompt, merge_summaries_prompt

logger = logging.getLogger(__name__)

# Approximate tokens per Chinese char for estimating summary sizes
_TOKENS_PER_CHAR = 1.5


async def create_chunk_summaries(
    llm: LLMAdapter,
    chapters: list[RawChapter],
    chunks: list[list[int]],
) -> list[ChunkSummary]:
    """Stage 2: Generate structured summaries for each chunk of chapters."""
    chapter_map = {ch.index: ch for ch in chapters}
    summaries: list[ChunkSummary] = []

    for chunk_idx, chapter_indices in enumerate(chunks):
        # Build chunk text from chapters
        chunk_parts = []
        titles = []
        for ci in chapter_indices:
            ch = chapter_map[ci]
            chunk_parts.append(f"=== {ch.title} ===\n{ch.content}")
            titles.append(ch.title)
        chunk_text = "\n\n".join(chunk_parts)

        messages = chunk_summary_prompt(chunk_text, titles)
        data = await llm.chat_json(messages, max_tokens=4096, temperature=0.0)

        summary = ChunkSummary(
            chunk_index=chunk_idx,
            covered_chapters=chapter_indices,
            plot_events=data.get("plot_events", []),
            characters=[CharacterInfo(**c) for c in data.get("characters", [])],
            world_settings=data.get("world_settings", []),
            foreshadowing=data.get("foreshadowing", []),
            emotional_arc=data.get("emotional_arc", ""),
            summary=data.get("summary", ""),
        )
        summaries.append(summary)
        logger.info(f"Chunk {chunk_idx + 1}/{len(chunks)} summarized")

    return summaries


def _summaries_to_text(summaries: list[ChunkSummary]) -> str:
    """Serialize summaries to text for prompt inclusion."""
    parts = []
    for s in summaries:
        parts.append(json.dumps(s.model_dump(), ensure_ascii=False, indent=2))
    return "\n---\n".join(parts)


async def _recursive_merge(
    llm: LLMAdapter,
    summaries: list[ChunkSummary],
    max_tokens: int,
) -> list[ChunkSummary]:
    """Recursively merge summaries until they fit in a single context window."""
    text = _summaries_to_text(summaries)
    estimated_tokens = int(len(text) * _TOKENS_PER_CHAR)

    if estimated_tokens <= max_tokens:
        return summaries

    # Split summaries into groups and merge each group
    group_size = max(2, len(summaries) // 3)
    merged: list[ChunkSummary] = []

    for i in range(0, len(summaries), group_size):
        group = summaries[i:i + group_size]
        group_text = _summaries_to_text(group)
        messages = merge_summaries_prompt(group_text)
        data = await llm.chat_json(messages, max_tokens=4096, temperature=0.0)

        all_covered = []
        for s in group:
            all_covered.extend(s.covered_chapters)

        merged_summary = ChunkSummary(
            chunk_index=len(merged),
            covered_chapters=sorted(set(all_covered)),
            plot_events=data.get("plot_events", []),
            characters=[CharacterInfo(**c) for c in data.get("characters", [])],
            world_settings=data.get("world_settings", []),
            foreshadowing=data.get("foreshadowing", []),
            emotional_arc=data.get("emotional_arc", ""),
            summary=data.get("summary", ""),
        )
        merged.append(merged_summary)

    # Recurse if still too large
    return await _recursive_merge(llm, merged, max_tokens)


async def synthesize_book_structure(
    llm: LLMAdapter,
    summaries: list[ChunkSummary],
    max_tokens: int = 100000,
) -> BookStructure:
    """Stage 3: Merge summaries and synthesize full book structure."""
    # First ensure summaries fit in context
    merged = await _recursive_merge(llm, summaries, max_tokens)
    summaries_text = _summaries_to_text(merged)

    messages = structure_synthesis_prompt(summaries_text)
    data = await llm.chat_json(messages, max_tokens=8192, temperature=0.0)

    return BookStructure(**data)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_summarizer.py -v`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/summarizer.py tests/test_summarizer.py
git commit -m "feat: chunk summarizer and book structure synthesizer (stages 2+3)"
```

---

### Task 8: Outline Planner (Stage 4)

**Files:**
- Create: `src/outline_planner.py`
- Create: `tests/test_outline_planner.py`

- [ ] **Step 1: Write failing tests**

```python
import json
import pytest

from src.outline_planner import generate_outline
from src.models import BookStructure, CharacterProfile, TurningPoint, Outline


@pytest.fixture
def sample_structure():
    return BookStructure(
        main_plot="主角从普通人成长为英雄",
        sub_plots=["爱情线", "师徒线"],
        character_profiles=[
            CharacterProfile(name="张三", description="主角", arc="从懦弱到勇敢"),
        ],
        world_building=["修仙世界"],
        key_turning_points=[
            TurningPoint(chapter_range="1-10", event="入门", impact="开启修仙之路"),
        ],
        writing_style="朴实有力",
    )


@pytest.mark.asyncio
async def test_generate_outline(mock_llm, sample_structure):
    outline_data = {
        "chapters": [
            {
                "chapter": i + 1,
                "title": f"第{i+1}章标题",
                "target_words": 1100,
                "source_chapters": [i * 3, i * 3 + 1, i * 3 + 2],
                "plot_points": [f"剧情点{i+1}"],
                "characters_involved": ["张三"],
                "tone": "平稳",
            }
            for i in range(60)
        ]
    }
    mock_llm.set_responses([json.dumps(outline_data, ensure_ascii=False)])
    outline = await generate_outline(mock_llm, sample_structure)
    assert isinstance(outline, Outline)
    assert len(outline.chapters) == 60
    assert outline.chapters[0].chapter == 1
    assert outline.chapters[59].chapter == 60
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_outline_planner.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/outline_planner.py`**

```python
from __future__ import annotations

import json
import logging

from src.llm.base import LLMAdapter
from src.models import BookStructure, Outline, OutlineChapter
from src.prompts import outline_prompt

logger = logging.getLogger(__name__)


async def generate_outline(llm: LLMAdapter, structure: BookStructure) -> Outline:
    """Stage 4: Generate 60-chapter outline from book structure."""
    structure_json = json.dumps(structure.model_dump(), ensure_ascii=False, indent=2)
    messages = outline_prompt(structure_json)
    data = await llm.chat_json(messages, max_tokens=16384, temperature=0.0)

    chapters = [OutlineChapter(**ch) for ch in data["chapters"]]
    logger.info(f"Generated outline with {len(chapters)} chapters")
    return Outline(chapters=chapters)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_outline_planner.py -v`
Expected: 1 test PASS

- [ ] **Step 5: Commit**

```bash
git add src/outline_planner.py tests/test_outline_planner.py
git commit -m "feat: outline planner generates 60-chapter outline (stage 4)"
```

---

### Task 9: Chapter Rewriter (Stage 5)

**Files:**
- Create: `src/rewriter.py`
- Create: `tests/test_rewriter.py`

- [ ] **Step 1: Write failing tests**

```python
import json
import pytest

from src.rewriter import rewrite_chapter, generate_chapter_summary, update_rolling_summary
from src.models import (
    OutlineChapter, RawChapter, BookStructure, CharacterProfile,
    TurningPoint, RollingSummary, ChapterSummaryEntry,
)


@pytest.fixture
def sample_outline_chapter():
    return OutlineChapter(
        chapter=1, title="开端", target_words=1100,
        source_chapters=[0, 1, 2],
        plot_points=["主角登场", "初遇导师"],
        characters_involved=["张三", "李四"],
        tone="平稳叙事",
    )


@pytest.fixture
def sample_raw_chapters():
    return [
        RawChapter(index=0, title="第1章", content="原文内容0" * 50, char_count=250),
        RawChapter(index=1, title="第2章", content="原文内容1" * 50, char_count=250),
        RawChapter(index=2, title="第3章", content="原文内容2" * 50, char_count=250),
    ]


@pytest.fixture
def sample_structure():
    return BookStructure(
        main_plot="成长故事", sub_plots=["支线"],
        character_profiles=[CharacterProfile(name="张三", description="主角", arc="成长")],
        world_building=["修仙世界"],
        key_turning_points=[TurningPoint(chapter_range="1-5", event="入门", impact="开始")],
        writing_style="朴实",
    )


@pytest.mark.asyncio
async def test_rewrite_chapter(mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure):
    rewritten_text = "重写后的章节内容。" * 55  # ~550 chars, close enough
    mock_llm.set_responses([rewritten_text])
    result = await rewrite_chapter(
        mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure, None,
    )
    assert len(result) > 0
    assert "重写后" in result


@pytest.mark.asyncio
async def test_rewrite_chapter_retries_on_bad_word_count(mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure):
    """If first attempt is too short, retries once."""
    short_text = "太短了。"
    good_text = "重写后的章节内容。" * 55
    mock_llm.set_responses([short_text, good_text])
    result = await rewrite_chapter(
        mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure, None,
    )
    assert len(mock_llm.calls) == 2  # Called twice due to retry
    assert "重写后" in result


@pytest.mark.asyncio
async def test_generate_chapter_summary(mock_llm):
    mock_llm.set_responses(["这是第一章的摘要内容。"])
    summary = await generate_chapter_summary(mock_llm, "章节正文内容", 1)
    assert "摘要" in summary


def test_update_rolling_summary_under_limit():
    """When fewer than 5 recent entries, no compression needed."""
    current = RollingSummary(recent=[], compressed="")
    new_entry = ChapterSummaryEntry(chapter=1, summary="第一章摘要")
    updated = update_rolling_summary(current, new_entry, compress_threshold=5)
    assert len(updated.recent) == 1


def test_update_rolling_summary_triggers_compression():
    """When reaching threshold, oldest entries move to compressed."""
    entries = [ChapterSummaryEntry(chapter=i, summary=f"第{i}章摘要") for i in range(1, 6)]
    current = RollingSummary(recent=entries, compressed="")
    new_entry = ChapterSummaryEntry(chapter=6, summary="第6章摘要")
    updated = update_rolling_summary(current, new_entry, compress_threshold=5)
    # Should keep 5 most recent (2-6), move oldest to compressed
    assert len(updated.recent) == 5
    assert updated.recent[0].chapter == 2
    assert "第1章摘要" in updated.compressed
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_rewriter.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/rewriter.py`**

```python
from __future__ import annotations

import json
import logging

from src.llm.base import LLMAdapter
from src.models import (
    OutlineChapter, RawChapter, BookStructure, RollingSummary,
    ChapterSummaryEntry, ChunkSummary,
)
from src.prompts import rewrite_chapter_prompt, chapter_summary_prompt

logger = logging.getLogger(__name__)


def _build_book_settings(structure: BookStructure) -> str:
    """Build a compact settings string from book structure."""
    chars = "\n".join(
        f"- {cp.name}：{cp.description}（{cp.arc}）"
        for cp in structure.character_profiles
    )
    settings = "\n".join(f"- {s}" for s in structure.world_building)
    return f"【人物】\n{chars}\n\n【世界观】\n{settings}"


async def rewrite_chapter(
    llm: LLMAdapter,
    outline_chapter: OutlineChapter,
    source_chapters: list[RawChapter],
    structure: BookStructure,
    rolling_summary: RollingSummary | None,
    chunk_summaries: list[ChunkSummary] | None = None,
) -> str:
    """Stage 5: Rewrite a single chapter. Retries once if word count is off by >20%."""
    book_settings = _build_book_settings(structure)

    # Build source text — if too long, fall back to summaries
    source_text_parts = [f"=== {ch.title} ===\n{ch.content}" for ch in source_chapters]
    source_text = "\n\n".join(source_text_parts)

    # If source text is very long (>50K chars), use summaries instead
    if len(source_text) > 50000 and chunk_summaries:
        relevant_indices = set(outline_chapter.source_chapters)
        relevant_summaries = [
            s for s in chunk_summaries
            if set(s.covered_chapters) & relevant_indices
        ]
        summary_parts = [s.summary for s in relevant_summaries]
        # Keep some original text snippets for style reference (first 2000 chars of each source chapter)
        style_snippets = [ch.content[:2000] for ch in source_chapters[:3]]
        source_text = (
            "【原文摘要】\n" + "\n".join(summary_parts) +
            "\n\n【原文风格参考片段】\n" + "\n---\n".join(style_snippets)
        )

    messages = rewrite_chapter_prompt(
        outline_chapter, source_text, book_settings,
        rolling_summary, structure.writing_style,
    )

    result = await llm.chat(messages, max_tokens=4096, temperature=0.7)
    target = outline_chapter.target_words

    # Check word count — retry once if off by >20%
    if abs(len(result) - target) > target * 0.2:
        logger.warning(
            f"Chapter {outline_chapter.chapter}: got {len(result)} chars, "
            f"target {target}. Retrying with emphasis."
        )
        # Add emphasis on word count in retry
        messages[-1]["content"] += f"\n\n【重要提醒】请严格控制在{target}字左右！上次输出为{len(result)}字，偏差过大。"
        result = await llm.chat(messages, max_tokens=4096, temperature=0.7)

    return result


async def generate_chapter_summary(llm: LLMAdapter, chapter_text: str, chapter_number: int) -> str:
    """Generate a brief summary of a rewritten chapter."""
    messages = chapter_summary_prompt(chapter_text, chapter_number)
    return await llm.chat(messages, max_tokens=512, temperature=0.0)


def update_rolling_summary(
    current: RollingSummary,
    new_entry: ChapterSummaryEntry,
    compress_threshold: int = 5,
) -> RollingSummary:
    """Add a new chapter summary and compress old ones if needed."""
    recent = list(current.recent) + [new_entry]
    compressed = current.compressed

    if len(recent) > compress_threshold:
        # Move oldest entry to compressed
        oldest = recent.pop(0)
        if compressed:
            compressed = f"{compressed}\n第{oldest.chapter}章：{oldest.summary}"
        else:
            compressed = f"第{oldest.chapter}章：{oldest.summary}"

    return RollingSummary(recent=recent, compressed=compressed)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_rewriter.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/rewriter.py tests/test_rewriter.py
git commit -m "feat: chapter rewriter with rolling summary and word count control (stage 5)"
```

---

### Task 10: Output Merger (Stage 6)

**Files:**
- Create: `src/merger.py`
- Create: `tests/test_merger.py`

- [ ] **Step 1: Write failing tests**

```python
from pathlib import Path
from src.merger import merge_chapters
from src.models import OutlineChapter


def _make_outline_chapters(n: int) -> list[OutlineChapter]:
    return [
        OutlineChapter(
            chapter=i + 1, title=f"第{i+1}章 标题{i+1}", target_words=1100,
            source_chapters=[], plot_points=[], characters_involved=[], tone="",
        )
        for i in range(n)
    ]


def test_merge_chapters(tmp_path):
    rewritten_dir = tmp_path / "rewritten"
    rewritten_dir.mkdir()
    outline = _make_outline_chapters(3)
    for i in range(3):
        (rewritten_dir / f"chapter_{i+1:02d}.txt").write_text(f"第{i+1}章正文内容" * 50, encoding="utf-8")

    output_path = tmp_path / "output.txt"
    merge_chapters(outline, rewritten_dir, output_path)

    text = output_path.read_text(encoding="utf-8")
    assert "第1章 标题1" in text
    assert "第2章 标题2" in text
    assert "第3章 标题3" in text
    assert "第1章正文内容" in text


def test_merge_skips_missing(tmp_path):
    rewritten_dir = tmp_path / "rewritten"
    rewritten_dir.mkdir()
    outline = _make_outline_chapters(3)
    # Only write chapter 1 and 3
    (rewritten_dir / "chapter_01.txt").write_text("内容1", encoding="utf-8")
    (rewritten_dir / "chapter_03.txt").write_text("内容3", encoding="utf-8")

    output_path = tmp_path / "output.txt"
    merge_chapters(outline, rewritten_dir, output_path)

    text = output_path.read_text(encoding="utf-8")
    assert "内容1" in text
    assert "内容3" in text
    assert "第2章 标题2" in text  # Title still present
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_merger.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/merger.py`**

```python
from __future__ import annotations

import logging
from pathlib import Path

from src.models import OutlineChapter

logger = logging.getLogger(__name__)


def merge_chapters(
    outline: list[OutlineChapter],
    rewritten_dir: Path,
    output_path: Path,
) -> None:
    """Stage 6: Merge all rewritten chapters into a single TXT file."""
    parts: list[str] = []

    for ch in outline:
        file_path = rewritten_dir / f"chapter_{ch.chapter:02d}.txt"
        title_line = f"{ch.title}\n"

        if file_path.exists():
            content = file_path.read_text(encoding="utf-8").strip()
            parts.append(f"{title_line}\n{content}")
        else:
            logger.warning(f"Missing rewritten file: {file_path}")
            parts.append(f"{title_line}\n[本章内容缺失]")

    output_path.write_text("\n\n\n".join(parts), encoding="utf-8")
    logger.info(f"Merged {len(outline)} chapters to {output_path}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_merger.py -v`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/merger.py tests/test_merger.py
git commit -m "feat: output merger combines rewritten chapters into single TXT (stage 6)"
```

---

### Task 11: Pipeline Orchestrator

**Files:**
- Create: `src/pipeline.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing tests**

```python
import json
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.pipeline import Pipeline
from src.database import Database
from src.models import ProjectStage, ProviderType


def _outline_json(n_chapters: int = 60) -> str:
    chapters = [
        {
            "chapter": i + 1,
            "title": f"第{i+1}章 标题",
            "target_words": 1100,
            "source_chapters": [i],
            "plot_points": [f"事件{i+1}"],
            "characters_involved": ["主角"],
            "tone": "平稳",
        }
        for i in range(n_chapters)
    ]
    return json.dumps({"chapters": chapters}, ensure_ascii=False)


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
    # Check chapters_raw.json was created
    project_dir = pipeline._project_dir(project_id)
    assert (project_dir / "chapters_raw.json").exists()


import pytest_asyncio


@pytest.mark.asyncio
async def test_pipeline_creates_project_dir(pipeline_setup):
    pipeline, project_id, mock_llm, db = pipeline_setup
    await pipeline.run_stage1_parse(project_id)
    project_dir = pipeline._project_dir(project_id)
    assert project_dir.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/pipeline.py`**

```python
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Callable

from src.database import Database
from src.models import (
    ProjectStage, ParseResult, ChunkSummary, BookStructure,
    Outline, OutlineChapter, RawChapter, RollingSummary,
    ChapterSummaryEntry, ProviderType,
)
from src.chapter_parser import parse_chapters
from src.chunker import chunk_chapters
from src.summarizer import create_chunk_summaries, synthesize_book_structure
from src.outline_planner import generate_outline
from src.rewriter import rewrite_chapter, generate_chapter_summary, update_rolling_summary
from src.merger import merge_chapters
from src.llm import create_adapter
from src.llm.base import LLMAdapter

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, db: Database, data_dir: Path):
        self._db = db
        self._data_dir = data_dir
        self._progress_callback: Callable[[str, str], None] | None = None

    def set_progress_callback(self, callback: Callable[[str, str], None]):
        """Set a callback for progress updates: callback(stage, message)."""
        self._progress_callback = callback

    def _notify(self, stage: str, message: str):
        if self._progress_callback:
            self._progress_callback(stage, message)

    def _project_dir(self, project_id: str) -> Path:
        return self._data_dir / project_id

    def _ensure_project_dir(self, project_id: str) -> Path:
        d = self._project_dir(project_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "rewritten").mkdir(exist_ok=True)
        return d

    def _read_json(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_json(self, path: Path, data: Any):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Stage 1: Parse ---

    async def run_stage1_parse(self, project_id: str):
        project = await self._db.get_project(project_id)
        input_path = Path(project["input_path"])
        text = input_path.read_text(encoding="utf-8")

        await self._db.update_project_stage(project_id, ProjectStage.PARSING, "解析章节中...")
        self._notify("parsing", "解析章节中...")

        result = parse_chapters(text)
        project_dir = self._ensure_project_dir(project_id)

        # Copy input
        shutil.copy2(input_path, project_dir / "input.txt")

        # Save parsed chapters
        self._write_json(project_dir / "chapters_raw.json", result.model_dump())
        await self._db.update_project_meta(project_id, result.total_chars, len(result.chapters))
        self._notify("parsing", f"解析完成：{len(result.chapters)}个章节，共{result.total_chars}字")

    # --- Stage 2: Chunk Summaries ---

    async def run_stage2_summarize(self, project_id: str, llm: LLMAdapter, max_context_tokens: int):
        project_dir = self._project_dir(project_id)
        raw_data = self._read_json(project_dir / "chapters_raw.json")
        chapters = [RawChapter(**ch) for ch in raw_data["chapters"]]

        await self._db.update_project_stage(project_id, ProjectStage.SUMMARIZING, "生成分块摘要...")
        self._notify("summarizing", "分块中...")

        # Use 50% of context for source text
        chunk_token_limit = int(max_context_tokens * 0.5)
        chunks = chunk_chapters(chapters, chunk_token_limit)
        self._notify("summarizing", f"分为{len(chunks)}块，开始摘要...")

        summaries = await create_chunk_summaries(llm, chapters, chunks)
        self._write_json(
            project_dir / "chunk_summaries.json",
            [s.model_dump() for s in summaries],
        )
        self._notify("summarizing", f"摘要完成：{len(summaries)}块")

    # --- Stage 3: Structure Synthesis ---

    async def run_stage3_synthesize(self, project_id: str, llm: LLMAdapter, max_context_tokens: int):
        project_dir = self._project_dir(project_id)
        summaries_data = self._read_json(project_dir / "chunk_summaries.json")
        summaries = [ChunkSummary(**s) for s in summaries_data]

        await self._db.update_project_stage(project_id, ProjectStage.SYNTHESIZING, "合成全书结构...")
        self._notify("synthesizing", "合成全书结构中...")

        structure = await synthesize_book_structure(llm, summaries, max_context_tokens)
        self._write_json(project_dir / "book_structure.json", structure.model_dump())
        self._notify("synthesizing", "全书结构合成完成")

    # --- Stage 4: Outline ---

    async def run_stage4_outline(self, project_id: str, llm: LLMAdapter):
        project_dir = self._project_dir(project_id)
        structure_data = self._read_json(project_dir / "book_structure.json")
        structure = BookStructure(**structure_data)

        await self._db.update_project_stage(project_id, ProjectStage.OUTLINING, "生成60章大纲...")
        self._notify("outlining", "生成60章大纲中...")

        outline = await generate_outline(llm, structure)
        self._write_json(project_dir / "outline.json", outline.model_dump())
        self._notify("outlining", "大纲生成完成")

    # --- Stage 5: Rewrite ---

    async def run_stage5_rewrite(self, project_id: str, llm: LLMAdapter, start_from: int = 1):
        project_dir = self._project_dir(project_id)
        raw_data = self._read_json(project_dir / "chapters_raw.json")
        chapters = [RawChapter(**ch) for ch in raw_data["chapters"]]
        chapter_map = {ch.index: ch for ch in chapters}

        structure_data = self._read_json(project_dir / "book_structure.json")
        structure = BookStructure(**structure_data)

        outline_data = self._read_json(project_dir / "outline.json")
        outline = Outline(**outline_data)

        # Load chunk summaries for fallback
        summaries_data = self._read_json(project_dir / "chunk_summaries.json")
        chunk_summaries = [ChunkSummary(**s) for s in summaries_data]

        # Load or init rolling summary
        rolling_path = project_dir / "rolling_summary.json"
        if rolling_path.exists():
            rolling = RollingSummary(**self._read_json(rolling_path))
        else:
            rolling = RollingSummary(recent=[], compressed="")

        await self._db.update_project_stage(project_id, ProjectStage.REWRITING, f"改写中 0/{len(outline.chapters)}")

        for ch_outline in outline.chapters:
            if ch_outline.chapter < start_from:
                continue

            self._notify("rewriting", f"改写第{ch_outline.chapter}/{len(outline.chapters)}章...")
            await self._db.update_project_stage(
                project_id, ProjectStage.REWRITING,
                f"改写中 {ch_outline.chapter - 1}/{len(outline.chapters)}"
            )

            # Gather source chapters
            source_chs = [chapter_map[idx] for idx in ch_outline.source_chapters if idx in chapter_map]

            text = await rewrite_chapter(
                llm, ch_outline, source_chs, structure,
                rolling, chunk_summaries,
            )

            # Save rewritten chapter
            out_file = project_dir / "rewritten" / f"chapter_{ch_outline.chapter:02d}.txt"
            out_file.write_text(text, encoding="utf-8")

            # Update rolling summary
            summary_text = await generate_chapter_summary(llm, text, ch_outline.chapter)
            entry = ChapterSummaryEntry(chapter=ch_outline.chapter, summary=summary_text)
            rolling = update_rolling_summary(rolling, entry)
            self._write_json(rolling_path, rolling.model_dump())

            await self._db.update_rewritten_count(project_id, ch_outline.chapter)

        self._notify("rewriting", "全部章节改写完成")

    # --- Stage 6: Merge ---

    async def run_stage6_merge(self, project_id: str):
        project_dir = self._project_dir(project_id)
        outline_data = self._read_json(project_dir / "outline.json")
        outline = Outline(**outline_data)

        await self._db.update_project_stage(project_id, ProjectStage.MERGING, "合并输出...")
        self._notify("merging", "合并输出中...")

        merge_chapters(outline.chapters, project_dir / "rewritten", project_dir / "output.txt")
        await self._db.update_project_stage(project_id, ProjectStage.COMPLETED, "完成")
        self._notify("completed", "改写完成！")

    # --- Full Run ---

    async def run_all(self, project_id: str, llm: LLMAdapter, max_context_tokens: int):
        """Run all 6 stages sequentially."""
        await self.run_stage1_parse(project_id)
        await self.run_stage2_summarize(project_id, llm, max_context_tokens)
        await self.run_stage3_synthesize(project_id, llm, max_context_tokens)
        await self.run_stage4_outline(project_id, llm)
        await self.run_stage5_rewrite(project_id, llm)
        await self.run_stage6_merge(project_id)

    # --- Single Chapter Rewrite ---

    async def rewrite_single_chapter(self, project_id: str, llm: LLMAdapter, chapter_number: int):
        """Rewrite a single chapter (for the 'rewrite' button in UI)."""
        project_dir = self._project_dir(project_id)
        raw_data = self._read_json(project_dir / "chapters_raw.json")
        chapters = [RawChapter(**ch) for ch in raw_data["chapters"]]
        chapter_map = {ch.index: ch for ch in chapters}

        structure = BookStructure(**self._read_json(project_dir / "book_structure.json"))
        outline = Outline(**self._read_json(project_dir / "outline.json"))
        summaries_data = self._read_json(project_dir / "chunk_summaries.json")
        chunk_summaries = [ChunkSummary(**s) for s in summaries_data]

        rolling_path = project_dir / "rolling_summary.json"
        rolling = RollingSummary(**self._read_json(rolling_path)) if rolling_path.exists() else None

        ch_outline = outline.chapters[chapter_number - 1]
        source_chs = [chapter_map[idx] for idx in ch_outline.source_chapters if idx in chapter_map]

        text = await rewrite_chapter(llm, ch_outline, source_chs, structure, rolling, chunk_summaries)
        out_file = project_dir / "rewritten" / f"chapter_{chapter_number:02d}.txt"
        out_file.write_text(text, encoding="utf-8")

        # Update rolling summary for this chapter
        summary_text = await generate_chapter_summary(llm, text, chapter_number)
        if rolling:
            for entry in rolling.recent:
                if entry.chapter == chapter_number:
                    entry.summary = summary_text
                    break
            self._write_json(rolling_path, rolling.model_dump())

        return text
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_pipeline.py -v`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline.py tests/test_pipeline.py
git commit -m "feat: pipeline orchestrator manages all 6 stages with state tracking"
```

---

### Task 12: FastAPI Application and API Routes

**Files:**
- Create: `src/app.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: Write failing tests**

```python
import pytest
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


import pytest_asyncio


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_api.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/app.py`**

```python
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from src.database import Database
from src.models import ProviderConfigRequest, ProviderType, ProjectStage
from src.pipeline import Pipeline
from src.llm import create_adapter

logger = logging.getLogger(__name__)

# Global references set during lifespan
_db: Database | None = None
_pipeline: Pipeline | None = None
_data_dir: Path | None = None

# SSE progress queues per project
_progress_queues: dict[str, list[asyncio.Queue]] = {}


def _get_db() -> Database:
    assert _db is not None
    return _db


def _get_pipeline() -> Pipeline:
    assert _pipeline is not None
    return _pipeline


def create_app(data_dir: Path | None = None, db_path: Path | None = None) -> FastAPI:
    if data_dir is None:
        data_dir = Path("data")
    if db_path is None:
        db_path = data_dir / "novel_rewriter.db"

    projects_dir = data_dir / "projects"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global _db, _pipeline, _data_dir
        projects_dir.mkdir(parents=True, exist_ok=True)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        _db = Database(db_path)
        await _db.init()
        _pipeline = Pipeline(db=_db, data_dir=projects_dir)
        _data_dir = data_dir
        yield
        await _db.close()

    app = FastAPI(title="Novel Rewriter", lifespan=lifespan)

    static_dir = Path(__file__).parent.parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # --- UI ---

    @app.get("/")
    async def index():
        index_path = static_dir / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return {"message": "Novel Rewriter API"}

    # --- Projects API ---

    @app.get("/api/projects")
    async def list_projects():
        return await _get_db().list_projects()

    @app.get("/api/projects/{project_id}")
    async def get_project(project_id: str):
        project = await _get_db().get_project(project_id)
        if not project:
            raise HTTPException(404, "Project not found")
        return project

    @app.post("/api/projects")
    async def create_project(name: str = Form(...), file: UploadFile = File(...)):
        db = _get_db()
        pipeline = _get_pipeline()

        # Save uploaded file
        content = await file.read()
        text = content.decode("utf-8")

        project_id = await db.create_project(name, "")
        project_dir = projects_dir / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        input_path = project_dir / "input.txt"
        input_path.write_text(text, encoding="utf-8")

        # Update input path in DB
        await db._conn.execute(
            "UPDATE projects SET input_path = ? WHERE id = ?",
            (str(input_path), project_id),
        )
        await db._conn.commit()

        project = await db.get_project(project_id)
        return project

    @app.delete("/api/projects/{project_id}")
    async def delete_project(project_id: str):
        await _get_db().delete_project(project_id)
        return {"status": "ok"}

    @app.post("/api/projects/{project_id}/start")
    async def start_project(project_id: str, provider_id: int):
        db = _get_db()
        pipeline = _get_pipeline()

        project = await db.get_project(project_id)
        if not project:
            raise HTTPException(404, "Project not found")

        provider = await db.get_provider(provider_id)
        if not provider:
            raise HTTPException(400, "Provider not found")

        llm = create_adapter(
            ProviderType(provider["provider_type"]),
            api_key=provider["api_key"],
            model=provider["model"],
            base_url=provider["base_url"],
        )
        max_tokens = provider["max_context_tokens"]

        def progress_callback(stage: str, message: str):
            event_data = json.dumps({"stage": stage, "message": message}, ensure_ascii=False)
            if project_id in _progress_queues:
                for q in _progress_queues[project_id]:
                    q.put_nowait(event_data)

        pipeline.set_progress_callback(progress_callback)

        # Run in background task
        asyncio.create_task(_run_pipeline(pipeline, project_id, llm, max_tokens))
        return {"status": "started"}

    @app.post("/api/projects/{project_id}/rewrite-chapter")
    async def rewrite_single_chapter(project_id: str, chapter_number: int, provider_id: int):
        db = _get_db()
        pipeline = _get_pipeline()

        provider = await db.get_provider(provider_id)
        if not provider:
            raise HTTPException(400, "Provider not found")

        llm = create_adapter(
            ProviderType(provider["provider_type"]),
            api_key=provider["api_key"],
            model=provider["model"],
            base_url=provider["base_url"],
        )

        text = await pipeline.rewrite_single_chapter(project_id, llm, chapter_number)
        return {"chapter": chapter_number, "text": text}

    @app.get("/api/projects/{project_id}/chapters")
    async def list_chapters(project_id: str):
        project_dir = projects_dir / project_id
        rewritten_dir = project_dir / "rewritten"
        outline_path = project_dir / "outline.json"

        if not outline_path.exists():
            return []

        outline = json.loads(outline_path.read_text(encoding="utf-8"))
        result = []
        for ch in outline.get("chapters", []):
            num = ch["chapter"]
            file_path = rewritten_dir / f"chapter_{num:02d}.txt"
            entry = {
                "chapter": num,
                "title": ch["title"],
                "status": "completed" if file_path.exists() else "pending",
                "preview": "",
            }
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                entry["preview"] = content[:200]
            result.append(entry)
        return result

    @app.get("/api/projects/{project_id}/output")
    async def download_output(project_id: str):
        output_path = projects_dir / project_id / "output.txt"
        if not output_path.exists():
            raise HTTPException(404, "Output not ready")
        return FileResponse(output_path, filename="rewritten_novel.txt")

    # --- SSE Progress ---

    @app.get("/api/projects/{project_id}/progress")
    async def project_progress(project_id: str):
        queue: asyncio.Queue = asyncio.Queue()
        if project_id not in _progress_queues:
            _progress_queues[project_id] = []
        _progress_queues[project_id].append(queue)

        async def event_generator():
            try:
                while True:
                    data = await queue.get()
                    yield {"event": "progress", "data": data}
            except asyncio.CancelledError:
                _progress_queues[project_id].remove(queue)

        return EventSourceResponse(event_generator())

    # --- Providers API ---

    @app.get("/api/providers")
    async def list_providers():
        return await _get_db().list_providers()

    @app.post("/api/providers")
    async def add_provider(config: ProviderConfigRequest):
        db = _get_db()
        pid = await db.save_provider(
            config.name, config.provider_type, config.api_key,
            config.base_url, config.model, config.max_context_tokens,
        )
        return {"id": pid, "name": config.name}

    @app.delete("/api/providers/{provider_id}")
    async def delete_provider(provider_id: int):
        await _get_db().delete_provider(provider_id)
        return {"status": "ok"}

    # --- Intermediate Data ---

    @app.get("/api/projects/{project_id}/stage-data/{filename}")
    async def get_stage_data(project_id: str, filename: str):
        allowed = ["chapters_raw.json", "chunk_summaries.json", "book_structure.json", "outline.json", "rolling_summary.json"]
        if filename not in allowed:
            raise HTTPException(400, "Invalid filename")
        path = projects_dir / project_id / filename
        if not path.exists():
            raise HTTPException(404, "File not found")
        return json.loads(path.read_text(encoding="utf-8"))

    return app


async def _run_pipeline(pipeline: Pipeline, project_id: str, llm, max_tokens: int):
    """Background task to run the full pipeline."""
    try:
        await pipeline.run_all(project_id, llm, max_tokens)
    except Exception as e:
        logger.exception(f"Pipeline failed for project {project_id}")
        await _get_db().update_project_stage(project_id, ProjectStage.ERROR, str(e))
        if project_id in _progress_queues:
            error_data = json.dumps({"stage": "error", "message": str(e)}, ensure_ascii=False)
            for q in _progress_queues[project_id]:
                q.put_nowait(error_data)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_api.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/app.py tests/test_api.py run.py
git commit -m "feat: FastAPI app with project, provider, and progress APIs"
```

---

### Task 13: Web UI — HTML and CSS

**Files:**
- Create: `static/index.html`
- Create: `static/style.css`

- [ ] **Step 1: Create `static/style.css`**

```css
* { margin: 0; padding: 0; box-sizing: border-box; }

body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #f5f5f5;
    color: #333;
}

.container { max-width: 960px; margin: 0 auto; padding: 20px; }

nav {
    background: #2c3e50;
    color: white;
    padding: 12px 20px;
    display: flex;
    gap: 20px;
    align-items: center;
}
nav a { color: white; text-decoration: none; cursor: pointer; }
nav a:hover { text-decoration: underline; }
nav .title { font-size: 18px; font-weight: bold; margin-right: 30px; }

.view { display: none; }
.view.active { display: block; }

/* Cards */
.card {
    background: white;
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

/* Buttons */
.btn {
    padding: 8px 16px;
    border: none;
    border-radius: 4px;
    cursor: pointer;
    font-size: 14px;
}
.btn-primary { background: #3498db; color: white; }
.btn-primary:hover { background: #2980b9; }
.btn-danger { background: #e74c3c; color: white; }
.btn-danger:hover { background: #c0392b; }
.btn-success { background: #27ae60; color: white; }
.btn-success:hover { background: #219a52; }
.btn-sm { padding: 4px 10px; font-size: 12px; }

/* Forms */
.form-group { margin-bottom: 12px; }
.form-group label { display: block; margin-bottom: 4px; font-weight: 500; }
.form-group input, .form-group select {
    width: 100%;
    padding: 8px;
    border: 1px solid #ddd;
    border-radius: 4px;
}

/* Progress */
.progress-bar {
    background: #ecf0f1;
    border-radius: 4px;
    height: 24px;
    margin: 10px 0;
    overflow: hidden;
}
.progress-fill {
    background: #3498db;
    height: 100%;
    transition: width 0.3s;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 12px;
}

/* Stage pipeline */
.stages {
    display: flex;
    gap: 4px;
    margin: 16px 0;
}
.stage {
    flex: 1;
    text-align: center;
    padding: 8px 4px;
    background: #ecf0f1;
    border-radius: 4px;
    font-size: 12px;
}
.stage.completed { background: #27ae60; color: white; }
.stage.active { background: #3498db; color: white; }
.stage.error { background: #e74c3c; color: white; }

/* Chapter list */
.chapter-list { max-height: 500px; overflow-y: auto; }
.chapter-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 12px;
    border-bottom: 1px solid #eee;
}
.chapter-item .status {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 10px;
}
.chapter-item .status.completed { background: #27ae60; }
.chapter-item .status.pending { background: #bdc3c7; }

/* Provider list */
.provider-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px;
    border-bottom: 1px solid #eee;
}

.modal-overlay {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0,0,0,0.5);
    z-index: 100;
    align-items: center;
    justify-content: center;
}
.modal-overlay.active { display: flex; }
.modal {
    background: white;
    border-radius: 8px;
    padding: 24px;
    max-width: 500px;
    width: 90%;
}
.modal h3 { margin-bottom: 16px; }

.text-muted { color: #999; font-size: 13px; }
.mt-2 { margin-top: 8px; }
.mb-2 { margin-bottom: 8px; }
.flex { display: flex; }
.gap-2 { gap: 8px; }
.flex-1 { flex: 1; }
```

- [ ] **Step 2: Create `static/index.html`**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Novel Rewriter</title>
    <link rel="stylesheet" href="/static/style.css">
</head>
<body>
    <nav>
        <span class="title">Novel Rewriter</span>
        <a onclick="showView('projects')">项目列表</a>
        <a onclick="showView('settings')">设置</a>
    </nav>

    <div class="container">
        <!-- View: Project List -->
        <div id="view-projects" class="view active">
            <h2 style="margin: 16px 0">项目列表</h2>
            <div class="card">
                <h3>新建项目</h3>
                <form id="create-form" class="mt-2">
                    <div class="form-group">
                        <label>项目名称</label>
                        <input type="text" id="project-name" required placeholder="输入项目名称">
                    </div>
                    <div class="form-group">
                        <label>上传小说 (TXT)</label>
                        <input type="file" id="project-file" accept=".txt" required>
                    </div>
                    <button type="submit" class="btn btn-primary">创建项目</button>
                </form>
            </div>
            <div id="project-list"></div>
        </div>

        <!-- View: Project Detail -->
        <div id="view-detail" class="view">
            <a onclick="showView('projects')" style="cursor:pointer">&larr; 返回列表</a>
            <h2 id="detail-title" style="margin: 12px 0"></h2>

            <div class="stages" id="stage-bar"></div>

            <div class="card">
                <div id="detail-status" class="mb-2"></div>
                <div class="flex gap-2">
                    <select id="provider-select"></select>
                    <button class="btn btn-success" onclick="startProject()">开始改写</button>
                    <button class="btn btn-primary" onclick="downloadOutput()">下载结果</button>
                </div>
            </div>

            <div class="card">
                <h3>章节列表</h3>
                <div id="chapter-list" class="chapter-list mt-2"></div>
            </div>
        </div>

        <!-- View: Settings -->
        <div id="view-settings" class="view">
            <h2 style="margin: 16px 0">API 设置</h2>
            <div class="card">
                <div class="flex" style="justify-content:space-between;align-items:center">
                    <h3>API 提供商</h3>
                    <button class="btn btn-primary btn-sm" onclick="showAddProvider()">添加提供商</button>
                </div>
                <div id="provider-list" class="mt-2"></div>
            </div>
        </div>
    </div>

    <!-- Modal: Add Provider -->
    <div class="modal-overlay" id="modal-provider">
        <div class="modal">
            <h3>添加 API 提供商</h3>
            <form id="provider-form">
                <div class="form-group">
                    <label>名称</label>
                    <input type="text" id="prov-name" required placeholder="如：OpenAI、DeepSeek">
                </div>
                <div class="form-group">
                    <label>类型</label>
                    <select id="prov-type">
                        <option value="openai_compat">OpenAI 兼容</option>
                        <option value="anthropic">Anthropic</option>
                    </select>
                </div>
                <div class="form-group">
                    <label>API Key</label>
                    <input type="password" id="prov-key" required>
                </div>
                <div class="form-group">
                    <label>Base URL (OpenAI 兼容需填写)</label>
                    <input type="text" id="prov-url" placeholder="https://api.openai.com/v1">
                </div>
                <div class="form-group">
                    <label>模型</label>
                    <input type="text" id="prov-model" required placeholder="如：gpt-4o">
                </div>
                <div class="form-group">
                    <label>最大上下文 Tokens</label>
                    <input type="number" id="prov-tokens" value="128000">
                </div>
                <div class="flex gap-2">
                    <button type="submit" class="btn btn-primary">保存</button>
                    <button type="button" class="btn" onclick="hideModal('modal-provider')">取消</button>
                </div>
            </form>
        </div>
    </div>

    <script src="/static/app.js"></script>
</body>
</html>
```

- [ ] **Step 3: Commit**

```bash
git add static/index.html static/style.css
git commit -m "feat: web UI HTML structure and CSS styles"
```

---

### Task 14: Web UI — JavaScript

**Files:**
- Create: `static/app.js`

- [ ] **Step 1: Create `static/app.js`**

```javascript
// State
let currentProjectId = null;
let eventSource = null;

// --- Navigation ---

function showView(name) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.getElementById('view-' + name).classList.add('active');
    if (name === 'projects') loadProjects();
    if (name === 'settings') loadProviders();
}

// --- API helpers ---

async function api(url, options = {}) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
        const text = await resp.text();
        throw new Error(text);
    }
    return resp.json();
}

// --- Projects ---

async function loadProjects() {
    const projects = await api('/api/projects');
    const container = document.getElementById('project-list');
    if (projects.length === 0) {
        container.innerHTML = '<p class="text-muted mt-2">暂无项目</p>';
        return;
    }
    container.innerHTML = projects.map(p => `
        <div class="card" style="cursor:pointer" onclick="openProject('${p.id}')">
            <div class="flex" style="justify-content:space-between">
                <strong>${p.name}</strong>
                <span class="text-muted">${p.stage}</span>
            </div>
            <div class="text-muted mt-2">
                ${p.total_chars ? p.total_chars + '字' : '未解析'} |
                改写进度: ${p.rewritten_chapters}/60
            </div>
        </div>
    `).join('');
}

document.getElementById('create-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const name = document.getElementById('project-name').value;
    const file = document.getElementById('project-file').files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('name', name);
    formData.append('file', file);

    await fetch('/api/projects', { method: 'POST', body: formData });
    document.getElementById('create-form').reset();
    loadProjects();
});

// --- Project Detail ---

const STAGES = [
    { key: 'parsing', label: '解析' },
    { key: 'summarizing', label: '摘要' },
    { key: 'synthesizing', label: '合成' },
    { key: 'outlining', label: '大纲' },
    { key: 'rewriting', label: '改写' },
    { key: 'merging', label: '合并' },
];

const STAGE_ORDER = ['created', 'parsing', 'summarizing', 'synthesizing', 'outlining', 'rewriting', 'merging', 'completed'];

async function openProject(id) {
    currentProjectId = id;
    showView('detail');

    const project = await api(`/api/projects/${id}`);
    document.getElementById('detail-title').textContent = project.name;
    document.getElementById('detail-status').textContent =
        `状态: ${project.stage} | ${project.stage_progress || ''}`;

    // Stage bar
    const currentIdx = STAGE_ORDER.indexOf(project.stage);
    document.getElementById('stage-bar').innerHTML = STAGES.map((s, i) => {
        const stageIdx = STAGE_ORDER.indexOf(s.key);
        let cls = '';
        if (project.stage === 'error') cls = 'error';
        else if (stageIdx < currentIdx) cls = 'completed';
        else if (stageIdx === currentIdx) cls = 'active';
        return `<div class="stage ${cls}">${s.label}</div>`;
    }).join('');

    // Load provider select
    const providers = await api('/api/providers');
    document.getElementById('provider-select').innerHTML =
        providers.map(p => `<option value="${p.id}">${p.name} (${p.model})</option>`).join('') ||
        '<option disabled>请先添加提供商</option>';

    // Load chapters
    await loadChapters(id);

    // Connect SSE
    connectSSE(id);
}

async function loadChapters(id) {
    try {
        const chapters = await api(`/api/projects/${id}/chapters`);
        const container = document.getElementById('chapter-list');
        if (chapters.length === 0) {
            container.innerHTML = '<p class="text-muted">大纲尚未生成</p>';
            return;
        }
        container.innerHTML = chapters.map(ch => `
            <div class="chapter-item">
                <div class="flex" style="align-items:center;gap:8px;flex:1">
                    <span class="status ${ch.status}"></span>
                    <span>第${ch.chapter}章 ${ch.title}</span>
                </div>
                <div class="flex gap-2" style="align-items:center">
                    <span class="text-muted">${ch.preview ? ch.preview.substring(0, 40) + '...' : ''}</span>
                    ${ch.status === 'completed' ?
                        `<button class="btn btn-sm btn-primary" onclick="rewriteChapter(${ch.chapter})">重写</button>` :
                        ''}
                </div>
            </div>
        `).join('');
    } catch (e) {
        document.getElementById('chapter-list').innerHTML = '<p class="text-muted">暂无数据</p>';
    }
}

async function startProject() {
    const select = document.getElementById('provider-select');
    const providerId = select.value;
    if (!providerId) return alert('请先选择提供商');

    await api(`/api/projects/${currentProjectId}/start?provider_id=${providerId}`, { method: 'POST' });
}

async function rewriteChapter(num) {
    const select = document.getElementById('provider-select');
    const providerId = select.value;
    if (!providerId) return alert('请先选择提供商');

    await api(`/api/projects/${currentProjectId}/rewrite-chapter?chapter_number=${num}&provider_id=${providerId}`, { method: 'POST' });
    await loadChapters(currentProjectId);
}

async function downloadOutput() {
    window.open(`/api/projects/${currentProjectId}/output`, '_blank');
}

// --- SSE ---

function connectSSE(projectId) {
    if (eventSource) eventSource.close();
    eventSource = new EventSource(`/api/projects/${projectId}/progress`);
    eventSource.addEventListener('progress', (e) => {
        const data = JSON.parse(e.data);
        document.getElementById('detail-status').textContent =
            `状态: ${data.stage} | ${data.message}`;
        // Refresh stage bar and chapters periodically
        openProject(projectId);
    });
    eventSource.onerror = () => {
        // Silently reconnect
    };
}

// --- Providers ---

async function loadProviders() {
    const providers = await api('/api/providers');
    const container = document.getElementById('provider-list');
    if (providers.length === 0) {
        container.innerHTML = '<p class="text-muted">暂无提供商</p>';
        return;
    }
    container.innerHTML = providers.map(p => `
        <div class="provider-item">
            <div>
                <strong>${p.name}</strong>
                <span class="text-muted"> - ${p.model}</span>
                <div class="text-muted">${p.provider_type} | ${p.max_context_tokens} tokens</div>
            </div>
            <button class="btn btn-danger btn-sm" onclick="deleteProvider(${p.id})">删除</button>
        </div>
    `).join('');
}

function showAddProvider() {
    document.getElementById('modal-provider').classList.add('active');
}

function hideModal(id) {
    document.getElementById(id).classList.remove('active');
}

document.getElementById('provider-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    await api('/api/providers', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            name: document.getElementById('prov-name').value,
            provider_type: document.getElementById('prov-type').value,
            api_key: document.getElementById('prov-key').value,
            base_url: document.getElementById('prov-url').value,
            model: document.getElementById('prov-model').value,
            max_context_tokens: parseInt(document.getElementById('prov-tokens').value),
        }),
    });
    hideModal('modal-provider');
    document.getElementById('provider-form').reset();
    loadProviders();
});

async function deleteProvider(id) {
    if (!confirm('确认删除此提供商？')) return;
    await api(`/api/providers/${id}`, { method: 'DELETE' });
    loadProviders();
}

// --- Init ---
loadProjects();
```

- [ ] **Step 2: Verify manually by starting the app**

Run: `cd E:/Project_Python/novel_rewriter_b && python run.py`
Expected: Server starts at http://127.0.0.1:8000, browser shows the UI with navigation, project list, and settings.

- [ ] **Step 3: Commit**

```bash
git add static/app.js
git commit -m "feat: web UI JavaScript with project management, SSE progress, and provider config"
```

---

### Task 15: Integration Test — Full Pipeline

**Files:**
- Modify: `tests/test_pipeline.py` (add full pipeline test)

- [ ] **Step 1: Add full pipeline integration test**

Append to `tests/test_pipeline.py`:

```python
@pytest.mark.asyncio
async def test_full_pipeline_small_novel(pipeline_setup):
    """Integration test: run all 6 stages on a small novel."""
    pipeline, project_id, mock_llm, db = pipeline_setup

    # Prepare mock responses for all stages:
    # Stage 2: 1 chunk summary
    chunk_summary = _chunk_summary_json()
    # Stage 3: book structure
    structure = _structure_json()
    # Stage 4: outline (use only 3 chapters for speed)
    outline = json.dumps({
        "chapters": [
            {
                "chapter": i + 1,
                "title": f"第{i+1}章 标题",
                "target_words": 1100,
                "source_chapters": [i * 3, i * 3 + 1, i * 3 + 2] if i * 3 + 2 < 10 else [9],
                "plot_points": [f"事件{i+1}"],
                "characters_involved": ["主角"],
                "tone": "平稳",
            }
            for i in range(3)
        ]
    }, ensure_ascii=False)
    # Stage 5: for each chapter, need rewrite response + summary response = 2 calls per chapter
    chapter_responses = []
    for i in range(3):
        chapter_responses.append("重写的章节内容。" * 55)  # rewrite
        chapter_responses.append(f"第{i+1}章摘要。")       # summary

    all_responses = [
        chunk_summary,   # stage 2: 1 chunk
        structure,       # stage 3
        outline,         # stage 4
    ] + chapter_responses  # stage 5

    mock_llm.set_responses(all_responses)

    # Monkey-patch pipeline to use mock LLM
    await pipeline.run_stage1_parse(project_id)
    await pipeline.run_stage2_summarize(project_id, mock_llm, 100000)
    await pipeline.run_stage3_synthesize(project_id, mock_llm, 100000)
    await pipeline.run_stage4_outline(project_id, mock_llm)
    await pipeline.run_stage5_rewrite(project_id, mock_llm)
    await pipeline.run_stage6_merge(project_id)

    # Verify final output
    project_dir = pipeline._project_dir(project_id)
    output = (project_dir / "output.txt").read_text(encoding="utf-8")
    assert "重写的章节内容" in output
    assert "第1章" in output

    # Verify DB state
    project = await db.get_project(project_id)
    assert project["stage"] == ProjectStage.COMPLETED.value
    assert project["rewritten_chapters"] == 3
```

- [ ] **Step 2: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_pipeline.py
git commit -m "test: integration test for full 6-stage pipeline"
```

---

### Task 16: Final Wiring and Run Verification

**Files:**
- Modify: `run.py` (ensure it works)
- Create: `data/.gitkeep`

- [ ] **Step 1: Create `data/.gitkeep`**

```
```

- [ ] **Step 2: Verify app starts successfully**

Run: `cd E:/Project_Python/novel_rewriter_b && python -c "from src.app import create_app; print('Import OK')"`
Expected: `Import OK`

- [ ] **Step 3: Run full test suite one final time**

Run: `python -m pytest tests/ -v --tb=short`
Expected: All tests PASS

- [ ] **Step 4: Final commit**

```bash
git add data/.gitkeep
git commit -m "chore: add data directory placeholder and verify full setup"
```
