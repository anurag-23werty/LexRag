"""PDF → cleaned page text. PyMuPDF for statutes (text-native PDFs); docling is added in Phase 7 for figures."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

# Lines that are page furniture, not statute text.
_NOISE_LINE = re.compile(
    r"""^(
        \d{1,3}                                   # bare page number
      | \(?[ivxlc]+\)?                            # roman page number, e.g. (x)
      | P\s?a\s?g\s?e\s*\|\s*\d+                  # "P a g e | 46"
      | THE\ CONSTITUTION\ OF\ INDIA              # running header
      | \((Part|PART)\s[^)]*\)                    # "(Part III.—Fundamental Rights)"
      | Chapters\ and\ Sections(\s+HomePage)?
      | HomePage(\s+Chapters\ and\ Sections)?
    )$""",
    re.VERBOSE,
)


@dataclass
class Page:
    number: int  # 1-based
    text: str


def _page_text_without_small_print(page: pymupdf.Page, ratio: float = 0.93) -> str:
    """Drop footnote lines: lines whose largest font is clearly smaller than the page's body font.

    Footnotes can appear anywhere in PDF text order, so font size is more reliable than position.
    Inline amendment markers ('1[') are small too, but share a line with body-size text, so they survive.
    """
    lines: list[tuple[float, str]] = []
    weight: dict[float, int] = {}
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            size = max(round(s["size"], 1) for s in spans)
            lines.append((size, "".join(s["text"] for s in line["spans"])))
            for s in spans:
                key = round(s["size"], 1)
                weight[key] = weight.get(key, 0) + len(s["text"])
    if not lines:
        return ""
    body = max(weight, key=weight.__getitem__)
    return "\n".join(text for size, text in lines if size >= body * ratio)


def read_pdf(path: str | Path, drop_small_print: bool = False) -> list[Page]:
    with pymupdf.open(path) as doc:
        return [
            Page(i + 1, _page_text_without_small_print(page) if drop_small_print else page.get_text())
            for i, page in enumerate(doc)
        ]


def clean_page(text: str) -> str:
    text = re.sub(r"[\ue000-\uf8ff]", "", text)  # private-use glyphs (e.g. U+F02A asterisks before Art. 370)
    lines = [re.sub(r"[ \t\u00a0]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln and not _NOISE_LINE.match(ln))


def clean_amendment_markers(text: str) -> str:
    """'1[(2) The States...]' → '(2) The States...'. Keeps the legal text, drops footnote reference numbers."""
    text = re.sub(r"(?<![\w(])\d{1,3}\*?\[", "", text)
    text = re.sub(r"^\d\*\s*$|^\*\s*$", "", text, flags=re.MULTILINE)  # '2* * * *' omission markers
    text = re.sub(r"\n{2,}", "\n", text)
    return text
