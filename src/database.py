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
