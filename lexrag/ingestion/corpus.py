"""Official sources of the statute corpus."""
from pathlib import Path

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
