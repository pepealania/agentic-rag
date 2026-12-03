from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A source document loaded from the raw data directory."""

    document_id: str
    source: str
    text: str
    employee_id: str | None = None


class Chunk(BaseModel):
    """A chunk of a source document used for retrieval."""

    chunk_id: str
    document_id: str
    source: str
    text: str
    chunk_index: int = Field(ge=0)
    employee_id: str | None = None


class RetrievedChunk(BaseModel):
    """A chunk returned by the vector store."""

    chunk_id: str
    document_id: str
    source: str
    text: str
    chunk_index: int = Field(ge=0)
    score: float
    employee_id: str | None = None


class Question(BaseModel):
    """An evaluation question."""

    question_id: str
    question: str
    answer: str | None = None
    source_ids: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """A citation referring to a retrieved source chunk."""

    chunk_id: str
    document_id: str
    source: str


class Answer(BaseModel):
    """Structured answer shared by baseline and Agentic RAG."""

    question_id: str
    answer: str

    facts: list[str] = Field(default_factory=list)
    indicators: list[str] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)

    citations: list[Citation] = Field(default_factory=list)

    human_review: bool = False

    # Baseline-compatible field.
    abstained: bool = False
