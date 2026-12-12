"""Extract readable text from uploaded resumes."""

import re
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.table import Table
from pypdf import PdfReader


def _docx_text(data: bytes) -> str:
    lines = []
    for block in Document(BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        else:
            lines.append(block.text)
    return "\n".join(lines)


def extract_text(filename: str, data: bytes) -> str:
    """Return cleaned resume text, or an empty string if extraction fails."""
    try:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(BytesIO(data))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        elif suffix == ".docx":
            text = _docx_text(data)
        elif suffix in {".txt", ".md"}:
            text = data.decode("utf-8-sig", errors="replace")
        else:
            text = data.decode("utf-8-sig")

        # Preserve lines so headings and adjacent resume entries stay distinct.
        lines = [" ".join(line.split()) for line in text.splitlines()]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    except Exception:
        # The upload route can flag one unreadable file and keep the rest.
        return ""
