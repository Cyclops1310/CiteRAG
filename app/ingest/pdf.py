"""PDF -> list of page texts (index i = page i+1)."""
import re
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader


def read_pdf(source: Path | BinaryIO) -> tuple[str | None, list[str]]:
    """Return (metadata title or None, page texts). Pages with no extractable text
    (scanned images) come back as "" so page numbers stay aligned."""
    reader = PdfReader(source)
    title = None
    if reader.metadata and reader.metadata.title:
        title = reader.metadata.title.strip() or None
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # one broken page must not kill the whole document
            pages.append("")
    return title, pages


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "doc"


def title_from_filename(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip().title()
