from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field


# --- v0 (legacy pipeline) ----------------------------------------------------------------------------------
class ChatAnswer(BaseModel):
    """Validate chat answer type and length."""
    answer: Annotated[str, Field(min_length=1, max_length=4096)]


class PromptType(str, Enum):
    CONTEXTUALIZE_QUESTION = "contextualize_question"
    CONTEXT_QA = "context_qa"


class UploadResponse(BaseModel):
    session_id: str
    indexed: bool
    message: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str


# --- grounded generation (ARCHITECTURE.md §6.2) ------------------------------------------------------------
class LLMCitation(BaseModel):
    """What the LLM writes. It cites sources by number; the system maps numbers to real chunks."""
    source: int = Field(description="Number of the <source> the quote comes from")
    quote: str = Field(description="Exact span copied verbatim from that source, at most 40 words")


class LLMAnswer(BaseModel):
    """Schema the LLM must fill (structured output)."""
    answerable: bool = Field(description="False if the sources do not contain the answer")
    answer: str = Field(description="Answer with [n] markers after each claim, n = source number")
    citations: list[LLMCitation] = Field(description="One entry per [n] marker used in the answer")
    confidence: Literal["high", "medium", "low"]


class Citation(BaseModel):
    """A verified citation returned to callers."""
    marker: int                          # the [n] used in the answer text
    chunk_id: int
    act: str | None
    reference: str                       # "Article 21", "Section 103" — derived from the chunk, never the LLM
    ref: str | None                      # stable key, e.g. "bns/section-103"
    quote: str


class ToCheck(BaseModel):
    """A cited sentence the number rule passed, left for the NLI model (the reader's browser runs it)."""
    sentence: str                        # without its [n] markers
    sources: list[int]                   # the [n] it cites
    parts: list[str]                     # each must be entailed by some window of those sources (nli.parts)


class GroundedAnswer(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    grounded: bool = False               # ≥1 verified citation, none dropped, no marker to unverified support
    dropped_citations: int = 0           # citations removed because the quote was not found in the source
    markers_inserted: int = 0            # [n] markers the model forgot, placed by quote–sentence alignment
    uncited: list[str] = Field(default_factory=list)     # sentences no quote covers (see generation/coverage.py)
    unsupported: list[str] = Field(default_factory=list)  # cited sentences the NLI check doesn't find in their sections
    to_check: list[ToCheck] = Field(default_factory=list)  # sentences for the browser's NLI check (empty if the server ran it)
    attempts: int = 1                    # generation attempts (regenerated once if no citation verified)


NOT_COVERED = "The provided sources do not cover this."
