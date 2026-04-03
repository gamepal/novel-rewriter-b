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

    async def run_stage1_parse(self, project_id: str):
        project = await self._db.get_project(project_id)
        input_path = Path(project["input_path"])
        text = input_path.read_text(encoding="utf-8")

        await self._db.update_project_stage(project_id, ProjectStage.PARSING, "解析章节中...")
        self._notify("parsing", "解析章节中...")

        result = parse_chapters(text)
        project_dir = self._ensure_project_dir(project_id)

        shutil.copy2(input_path, project_dir / "input.txt")
        self._write_json(project_dir / "chapters_raw.json", result.model_dump())
        await self._db.update_project_meta(project_id, result.total_chars, len(result.chapters))
        self._notify("parsing", f"解析完成：{len(result.chapters)}个章节，共{result.total_chars}字")

    async def run_stage2_summarize(self, project_id: str, llm: LLMAdapter, max_context_tokens: int):
        project_dir = self._project_dir(project_id)
        raw_data = self._read_json(project_dir / "chapters_raw.json")
        chapters = [RawChapter(**ch) for ch in raw_data["chapters"]]

        await self._db.update_project_stage(project_id, ProjectStage.SUMMARIZING, "生成分块摘要...")
        self._notify("summarizing", "分块中...")

        chunk_token_limit = int(max_context_tokens * 0.5)
        chunks = chunk_chapters(chapters, chunk_token_limit)
        self._notify("summarizing", f"分为{len(chunks)}块，开始摘要...")

        summaries = await create_chunk_summaries(llm, chapters, chunks)
        self._write_json(
            project_dir / "chunk_summaries.json",
            [s.model_dump() for s in summaries],
        )
        self._notify("summarizing", f"摘要完成：{len(summaries)}块")

    async def run_stage3_synthesize(self, project_id: str, llm: LLMAdapter, max_context_tokens: int):
        project_dir = self._project_dir(project_id)
        summaries_data = self._read_json(project_dir / "chunk_summaries.json")
        summaries = [ChunkSummary(**s) for s in summaries_data]

        await self._db.update_project_stage(project_id, ProjectStage.SYNTHESIZING, "合成全书结构...")
        self._notify("synthesizing", "合成全书结构中...")

        structure = await synthesize_book_structure(llm, summaries, max_context_tokens)
        self._write_json(project_dir / "book_structure.json", structure.model_dump())
        self._notify("synthesizing", "全书结构合成完成")

    async def run_stage4_outline(self, project_id: str, llm: LLMAdapter):
        project_dir = self._project_dir(project_id)
        structure_data = self._read_json(project_dir / "book_structure.json")
        structure = BookStructure(**structure_data)

        await self._db.update_project_stage(project_id, ProjectStage.OUTLINING, "生成60章大纲...")
        self._notify("outlining", "生成60章大纲中...")

        outline = await generate_outline(llm, structure)
        self._write_json(project_dir / "outline.json", outline.model_dump())
        self._notify("outlining", "大纲生成完成")

    async def run_stage5_rewrite(self, project_id: str, llm: LLMAdapter, start_from: int = 1):
        project_dir = self._project_dir(project_id)
        raw_data = self._read_json(project_dir / "chapters_raw.json")
        chapters = [RawChapter(**ch) for ch in raw_data["chapters"]]
        chapter_map = {ch.index: ch for ch in chapters}

        structure_data = self._read_json(project_dir / "book_structure.json")
        structure = BookStructure(**structure_data)

        outline_data = self._read_json(project_dir / "outline.json")
        outline = Outline(**outline_data)

        summaries_data = self._read_json(project_dir / "chunk_summaries.json")
        chunk_summaries = [ChunkSummary(**s) for s in summaries_data]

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

            source_chs = [chapter_map[idx] for idx in ch_outline.source_chapters if idx in chapter_map]

            text = await rewrite_chapter(
                llm, ch_outline, source_chs, structure,
                rolling, chunk_summaries,
            )

            out_file = project_dir / "rewritten" / f"chapter_{ch_outline.chapter:02d}.txt"
            out_file.write_text(text, encoding="utf-8")

            summary_text = await generate_chapter_summary(llm, text, ch_outline.chapter)
            entry = ChapterSummaryEntry(chapter=ch_outline.chapter, summary=summary_text)
            rolling = update_rolling_summary(rolling, entry)
            self._write_json(rolling_path, rolling.model_dump())

            await self._db.update_rewritten_count(project_id, ch_outline.chapter)

        self._notify("rewriting", "全部章节改写完成")

    async def run_stage6_merge(self, project_id: str):
        project_dir = self._project_dir(project_id)
        outline_data = self._read_json(project_dir / "outline.json")
        outline = Outline(**outline_data)

        await self._db.update_project_stage(project_id, ProjectStage.MERGING, "合并输出...")
        self._notify("merging", "合并输出中...")

        merge_chapters(outline.chapters, project_dir / "rewritten", project_dir / "output.txt")
        await self._db.update_project_stage(project_id, ProjectStage.COMPLETED, "完成")
        self._notify("completed", "改写完成！")

    async def run_all(self, project_id: str, llm: LLMAdapter, max_context_tokens: int):
        """Run all 6 stages, resuming from where we left off."""
        project = await self._db.get_project(project_id)
        stage = project["stage"]
        project_dir = self._project_dir(project_id)

        # Determine which stages to skip based on current state
        stage_order = [
            ProjectStage.CREATED.value,
            ProjectStage.PARSING.value,
            ProjectStage.SUMMARIZING.value,
            ProjectStage.SYNTHESIZING.value,
            ProjectStage.OUTLINING.value,
            ProjectStage.REWRITING.value,
            ProjectStage.MERGING.value,
        ]

        # Find the stage to resume from
        # If a stage was in progress (e.g. interrupted), we re-run it
        # If completed, we skip all prior stages
        current_idx = stage_order.index(stage) if stage in stage_order else 0

        if current_idx <= 0 or not (project_dir / "chapters_raw.json").exists():
            await self.run_stage1_parse(project_id)

        if current_idx <= 1 or not (project_dir / "chunk_summaries.json").exists():
            await self.run_stage2_summarize(project_id, llm, max_context_tokens)

        if current_idx <= 2 or not (project_dir / "book_structure.json").exists():
            await self.run_stage3_synthesize(project_id, llm, max_context_tokens)

        if current_idx <= 3 or not (project_dir / "outline.json").exists():
            await self.run_stage4_outline(project_id, llm)

        if current_idx <= 4:
            # For rewriting, detect how many chapters are already done
            start_from = 1
            rewritten_dir = project_dir / "rewritten"
            if rewritten_dir.exists():
                existing = list(rewritten_dir.glob("chapter_*.txt"))
                if existing:
                    start_from = len(existing) + 1
            await self.run_stage5_rewrite(project_id, llm, start_from=start_from)

        if current_idx <= 5:
            await self.run_stage6_merge(project_id)

    async def rewrite_single_chapter(self, project_id: str, llm: LLMAdapter, chapter_number: int):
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

        summary_text = await generate_chapter_summary(llm, text, chapter_number)
        if rolling:
            for entry in rolling.recent:
                if entry.chapter == chapter_number:
                    entry.summary = summary_text
                    break
            self._write_json(rolling_path, rolling.model_dump())

        return text
