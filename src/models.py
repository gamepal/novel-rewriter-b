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
