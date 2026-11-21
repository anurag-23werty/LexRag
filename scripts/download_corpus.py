"""Download the statute corpus (official government PDFs) into data/corpus/.

Usage: uv run python scripts/download_corpus.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import httpx

CORPUS_DIR = Path("data/corpus")

# act -> (title, official source URL)
SOURCES: dict[str, tuple[str, str]] = {
    "constitution": (
        "The Constitution of India",
        "https://www.legislative.gov.in/static/uploads/2025/07/95ef471035ee0b5e4e5b1cac3d3584c1.pdf",
    ),
    "bns": (
        "The Bharatiya Nyaya Sanhita, 2023",
        "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/DownloadPDF/BNS2023.pdf",
    ),
    "bnss": (
        "The Bharatiya Nagarik Suraksha Sanhita, 2023",
        "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/DownloadPDF/BNSS2023.pdf",
    ),
    "bsa": (
        "The Bharatiya Sakshya Adhiniyam, 2023",
        "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/DownloadPDF/BSA2023.pdf",
    ),
}


def download(act: str, force: bool = False) -> Path:
    _, url = SOURCES[act]
    out = CORPUS_DIR / f"{act}.pdf"
    if out.exists() and not force:
        return out
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120, headers={"User-Agent": "Mozilla/5.0"}) as client:
        resp = client.get(url)
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            raise ValueError(f"{url} did not return a PDF")
        out.write_bytes(resp.content)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()
    for act in SOURCES:
        path = download(act, args.force)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        print(f"{act:13s} {path}  {path.stat().st_size / 1e6:5.1f} MB  sha256:{digest}")


if __name__ == "__main__":
    main()
