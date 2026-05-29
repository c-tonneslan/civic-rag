"""Pydantic models for documents, chunks, retrieval results, and final answers.

A Document is one piece of legislation or one meeting, flattened into a single
text body plus metadata. Chunks are slices of that body that we index and
retrieve. Citations point back to the originating Document.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocKind = Literal["matter", "event"]


class Document(BaseModel):
    """One piece of legislation or one meeting, normalized for indexing."""

    id: str  # stable hash of source id + kind
    source_id: str  # ocd-matter-... or ocd-event-...
    kind: DocKind
    jurisdiction: str
    identifier: str  # human-readable bill # or meeting name
    title: str
    body: str  # full searchable text (title + status + sponsor list + action trail)
    source_url: str | None = None
    introduced_date: str | None = None  # ISO date string, kept as string for SQL simplicity
    status: str | None = None
    sponsors: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    """A slice of a document's body."""

    id: str  # f"{document_id}#{ord}"
    document_id: str
    ord: int
    text: str


class Hit(BaseModel):
    """One retrieval result."""

    chunk: Chunk
    document: Document
    score: float


class Citation(BaseModel):
    """A pointer surfaced in the final answer."""

    document_id: str
    identifier: str
    title: str
    source_url: str | None = None


class Answer(BaseModel):
    question: str
    text: str
    citations: list[Citation]
