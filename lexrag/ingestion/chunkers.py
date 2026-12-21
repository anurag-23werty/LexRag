"""Chunking strategies (ARCHITECTURE.md §4.3).

All strategies see the same document text: provisions rendered with their number/title and Part/Chapter
headings. So ablations compare *where* text is split, not *what* text is available.

Every chunk carries `refs` — the provisions it overlaps (e.g. ['bns/section-103']) — which the eval
framework uses for retrieval metrics regardless of strategy.
"""
from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from lexrag.ingestion.structure import ACTS, Provision


@dataclass
class Chunk:
    content: str
    act: str
    refs: list[str]
    structure_path: str
    page: int | None
    ordinal: int
    chunk_type: str = "text"
    article_no: str | None = None
    section_no: str | None = None
    key: str = ""                       # stable id within an index version
    parent_key: str | None = None
    is_parent: bool = False             # parent_child: parents are context-only (never searched)
    context_prefix: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.key}\n{self.content}".encode()).hexdigest()

    @property
    def embed_text(self) -> str:
        return f"{self.context_prefix}\n\n{self.content}" if self.context_prefix else self.content


# --- shared rendering ---------------------------------------------------------------------------------------
def provision_header(p: Provision) -> str:
    return f"{p.label}. {p.title}" if p.title and p.kind not in ("preamble", "schedule") else p.label


def render_document(provisions: list[Provision]) -> tuple[str, list[tuple[int, int, Provision]]]:
    """Full act text with Part/Chapter headings; returns text and (start, end, provision) spans."""
    out: list[str] = []
    spans: list[tuple[int, int, Provision]] = []
    pos = 0
    last_part = last_chapter = None

    def emit(s: str) -> None:
        nonlocal pos
        out.append(s)
        pos += len(s)

    for p in provisions:
        if p.part and p.part != last_part:
            emit(f"PART {p.part}" + (f" — {p.part_title}" if p.part_title else "") + "\n\n")
            last_part, last_chapter = p.part, None
        if p.chapter and p.chapter != last_chapter:
            emit(f"CHAPTER {p.chapter}" + (f" — {p.chapter_title}" if p.chapter_title else "") + "\n\n")
            last_chapter = p.chapter
        start = pos
        emit(f"{provision_header(p)}\n{p.text}")
        spans.append((start, pos, p))
        emit("\n\n")
    return "".join(out), spans


def _number_fields(p: Provision) -> dict:
    if p.kind == "article":
        return {"article_no": p.number}
    if p.kind == "section":
        return {"section_no": p.number}
    return {}


def _overlapping(spans, starts: list[int], a: int, b: int) -> list[Provision]:
    i = max(bisect_right(starts, a) - 1, 0)
    hits = []
    while i < len(spans) and spans[i][0] < b:
        if spans[i][1] > a:
            hits.append(spans[i][2])
        i += 1
    return hits


def _from_offsets(act: str, text: str, spans, pieces: list[tuple[int, str]], prefix: str) -> list[Chunk]:
    starts = [s for s, _, _ in spans]
    chunks = []
    for i, (offset, content) in enumerate(pieces):
        provs = _overlapping(spans, starts, offset, offset + len(content)) or [spans[-1][2]]
        first = provs[0]
        chunks.append(Chunk(
            content=content, act=act, refs=list(dict.fromkeys(p.ref for p in provs)),
            structure_path=first.structure_path, page=first.page_start, ordinal=i,
            key=f"{prefix}:{i}", **_number_fields(first),
        ))
    return chunks


# --- strategies ---------------------------------------------------------------------------------------------
def fixed(provisions: list[Provision], size: int = 1000, overlap: int = 200) -> list[Chunk]:
    """Fixed-size character windows. Baseline that ignores all structure."""
    act = provisions[0].act
    text, spans = render_document(provisions)
    step = size - overlap
    pieces = [(i, text[i:i + size]) for i in range(0, max(len(text) - overlap, 1), step)]
    return _from_offsets(act, text, spans, [(o, c) for o, c in pieces if c.strip()], f"{act}:fixed")


def recursive(provisions: list[Provision], size: int = 1000, overlap: int = 200) -> list[Chunk]:
    """RecursiveCharacterTextSplitter over the whole act (v0 behaviour)."""
    act = provisions[0].act
    text, spans = render_document(provisions)
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    docs = splitter.create_documents([text])
    pieces = [(d.metadata["start_index"], d.page_content) for d in docs]
    return _from_offsets(act, text, spans, pieces, f"{act}:recursive")


_CLAUSE_START = re.compile(r"(?m)^(?=\(\d+[A-Z]?\)|Explanation|Provided|Illustrations?\b|Exception)")


def _split_by_clauses(text: str, max_chars: int) -> list[str]:
    """Group sub-clauses '(1)', '(2)', provisos, explanations into pieces ≤ max_chars; hard-split leftovers."""
    parts = [p.strip() for p in _CLAUSE_START.split(text) if p.strip()]
    pieces: list[str] = []
    buf = ""
    for part in parts:
        if buf and len(buf) + len(part) + 1 > max_chars:
            pieces.append(buf)
            buf = ""
        buf = f"{buf}\n{part}" if buf else part
    if buf:
        pieces.append(buf)
    splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=150)
    out: list[str] = []
    for piece in pieces:
        out.extend([piece] if len(piece) <= max_chars else splitter.split_text(piece))
    return out


def structure_aware(provisions: list[Provision], max_chars: int = 2500) -> list[Chunk]:
    """One chunk per Article/Section; long ones split at clause boundaries, each piece keeps the header."""
    chunks: list[Chunk] = []
    for p in provisions:
        header = provision_header(p)
        bodies = [p.text] if len(p.text) + len(header) <= max_chars else _split_by_clauses(p.text, max_chars)
        for j, body in enumerate(bodies):
            suffix = f" (part {j + 1} of {len(bodies)})" if len(bodies) > 1 else ""
            chunks.append(Chunk(
                content=f"{header}{suffix}\n{body}", act=p.act, refs=[p.ref], structure_path=p.structure_path,
                page=p.page_start, ordinal=len(chunks), key=f"{p.ref}:{j}", **_number_fields(p),
                chunk_type="table" if p.table else "text",
            ))
    return chunks


def parent_child(provisions: list[Provision], child_size: int = 500, child_overlap: int = 100,
                 parent_max_chars: int = 4000) -> list[Chunk]:
    """Small children are searched; their parent (the whole provision, capped) is what the LLM reads."""
    parents = structure_aware(provisions, max_chars=parent_max_chars)
    splitter = RecursiveCharacterTextSplitter(chunk_size=child_size, chunk_overlap=child_overlap)
    out: list[Chunk] = []
    for parent in parents:
        parent.is_parent = True
        parent.key = f"parent:{parent.key}"
        parent.ordinal = len(out)
        out.append(parent)
        header, _, body = parent.content.partition("\n")
        for j, piece in enumerate(splitter.split_text(body) or [body]):
            out.append(Chunk(
                content=f"{header}\n{piece}", act=parent.act, refs=parent.refs,
                structure_path=parent.structure_path, page=parent.page, ordinal=len(out),
                key=f"{parent.key}:child:{j}", parent_key=parent.key,
                article_no=parent.article_no, section_no=parent.section_no, chunk_type=parent.chunk_type,
            ))
    return out


STRATEGIES = {
    "fixed": fixed,
    "recursive": recursive,
    "structure_aware": structure_aware,
    "parent_child": parent_child,
}


def chunk(provisions: list[Provision], strategy: str, **params) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[strategy](provisions, **params)


def act_title(act: str) -> str:
    return ACTS[act].title
