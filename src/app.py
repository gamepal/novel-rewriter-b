from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from src.database import Database
from src.models import ProviderConfigRequest, ProviderType, ProjectStage
from src.pipeline import Pipeline
from src.llm import create_adapter

logger = logging.getLogger(__name__)

_progress_queues: dict[str, list[asyncio.Queue]] = {}


async def _ensure_initialized(app: FastAPI, data_dir: Path, db_path: Path, projects_dir: Path):
    """Lazily initialize db and pipeline on app.state, safe for concurrent calls."""
    if getattr(app.state, "db", None) is not None:
        return

    # Use a lock to prevent double initialization
    if not hasattr(app.state, "_init_lock"):
        app.state._init_lock = asyncio.Lock()

    async with app.state._init_lock:
        if getattr(app.state, "db", None) is not None:
            return  # Another coroutine already initialized

        projects_dir.mkdir(parents=True, exist_ok=True)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        db = Database(db_path)
        await db.init()
        app.state.db = db
        app.state.pipeline = Pipeline(db=db, data_dir=projects_dir)
        app.state.data_dir = data_dir


def create_app(data_dir: Path | None = None, db_path: Path | None = None) -> FastAPI:
    if data_dir is None:
        data_dir = Path("data")
    if db_path is None:
        db_path = data_dir / "novel_rewriter.db"

    projects_dir = data_dir / "projects"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await _ensure_initialized(app, data_dir, db_path, projects_dir)
        yield
        db = getattr(app.state, "db", None)
        if db is not None:
            await db.close()
            app.state.db = None

    app = FastAPI(title="Novel Rewriter", lifespan=lifespan)

    static_dir = Path(__file__).parent.parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    async def get_db(request: Request) -> Database:
        await _ensure_initialized(request.app, data_dir, db_path, projects_dir)
        return request.app.state.db

    async def get_pipeline(request: Request) -> Pipeline:
        await _ensure_initialized(request.app, data_dir, db_path, projects_dir)
        return request.app.state.pipeline

    @app.get("/")
    async def index():
        index_path = static_dir / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return {"message": "Novel Rewriter API"}

    @app.get("/api/projects")
    async def list_projects(request: Request):
        db = await get_db(request)
        return await db.list_projects()

    @app.get("/api/projects/{project_id}")
    async def get_project(project_id: str, request: Request):
        db = await get_db(request)
        project = await db.get_project(project_id)
        if not project:
            raise HTTPException(404, "Project not found")
        return project

    @app.post("/api/projects")
    async def create_project(request: Request, name: str = Form(...), file: UploadFile = File(...)):
        db = await get_db(request)
        content = await file.read()
        text = content.decode("utf-8")

        project_id = await db.create_project(name, "")
        project_dir = projects_dir / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        input_path = project_dir / "input.txt"
        input_path.write_text(text, encoding="utf-8")

        await db._conn.execute(
            "UPDATE projects SET input_path = ? WHERE id = ?",
            (str(input_path), project_id),
        )
        await db._conn.commit()

        project = await db.get_project(project_id)
        return project

    @app.delete("/api/projects/{project_id}")
    async def delete_project(project_id: str, request: Request):
        db = await get_db(request)
        await db.delete_project(project_id)
        return {"status": "ok"}

    @app.post("/api/projects/{project_id}/start")
    async def start_project(project_id: str, provider_id: int, request: Request):
        db = await get_db(request)
        pipeline = await get_pipeline(request)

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
        asyncio.create_task(_run_pipeline(pipeline, project_id, llm, max_tokens, db))
        return {"status": "started"}

    @app.post("/api/projects/{project_id}/rewrite-chapter")
    async def rewrite_single_chapter(project_id: str, chapter_number: int, provider_id: int, request: Request):
        db = await get_db(request)
        pipeline = await get_pipeline(request)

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

    @app.get("/api/providers")
    async def list_providers(request: Request):
        db = await get_db(request)
        return await db.list_providers()

    @app.post("/api/providers")
    async def add_provider(config: ProviderConfigRequest, request: Request):
        db = await get_db(request)
        pid = await db.save_provider(
            config.name, config.provider_type, config.api_key,
            config.base_url, config.model, config.max_context_tokens,
        )
        return {"id": pid, "name": config.name}

    @app.delete("/api/providers/{provider_id}")
    async def delete_provider(provider_id: int, request: Request):
        db = await get_db(request)
        await db.delete_provider(provider_id)
        return {"status": "ok"}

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


async def _run_pipeline(pipeline: Pipeline, project_id: str, llm, max_tokens: int, db: Database):
    try:
        await pipeline.run_all(project_id, llm, max_tokens)
    except Exception as e:
        logger.exception(f"Pipeline failed for project {project_id}")
        await db.update_project_stage(project_id, ProjectStage.ERROR, str(e))
        if project_id in _progress_queues:
            error_data = json.dumps({"stage": "error", "message": str(e)}, ensure_ascii=False)
            for q in _progress_queues[project_id]:
                q.put_nowait(error_data)
