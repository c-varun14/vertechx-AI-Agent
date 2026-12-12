"""Extract readable text from uploaded resumes in any common format.

Text formats are read directly. Legacy office formats (DOC, RTF, ODT) go through LibreOffice.
Scanned PDFs and photos have no text layer, so `page_images` returns PNG/JPEG bytes that the
Extraction Agent sends to the model's vision input.
"""

import re
import shutil
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.table import Table
from pypdf import PdfReader
from striprtf.striprtf import rtf_to_text

OFFICE_FORMATS = {".doc", ".wpd"}
IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
HTML_FORMATS = {".html", ".htm"}
MIN_TEXT_CHARS = 40  # less than this from a PDF means it's a scan
CONVERT_TIMEOUT_S = 30


def _docx_text(data: bytes) -> str:
    lines = []
    for block in Document(BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        else:
            lines.append(block.text)
    return "\n".join(lines)


def _pdf_text(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


class _TextFromHTML(HTMLParser):
    """Collects visible text, putting block elements on their own lines."""
    BLOCKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "table"}

    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], False

    def handle_starttag(self, tag, attrs):
        self.skip = tag in ("script", "style")
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        self.skip = False

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _html_text(data: bytes) -> str:
    parser = _TextFromHTML()
    parser.feed(data.decode("utf-8", errors="replace"))
    return "".join(parser.parts)


def _odt_text(data: bytes) -> str:
    """ODT is a ZIP with the document in content.xml: every <text:p>/<text:h> is a line."""
    with zipfile.ZipFile(BytesIO(data)) as archive:
        xml = archive.read("content.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</text:(p|h)>|<text:line-break/>|<text:tab/>", "\n", xml)
    return _html_text(re.sub(r"<[^>]+>", "", xml).encode())


def _binary_strings(data: bytes) -> str:
    """Last resort for old binary .doc files: pull out runs of readable text (8-bit and UTF-16)."""
    ascii_runs = re.findall(rb"[\x20-\x7e\t\r\n]{4,}", data)
    utf16_runs = re.findall(rb"(?:[\x20-\x7e]\x00){4,}", data)
    runs = [r.decode("latin-1") for r in ascii_runs] + [r.decode("utf-16-le") for r in utf16_runs]
    return "\n".join(r for r in runs if sum(c.isalpha() for c in r) > len(r) / 2)


def _office_text(filename: str, data: bytes) -> str:
    """DOC → text with catdoc or LibreOffice, whichever is installed; raw string scan otherwise."""
    suffix = Path(filename).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / f"resume{suffix}"
        source.write_bytes(data)
        if suffix == ".doc" and shutil.which("catdoc"):
            result = subprocess.run(["catdoc", "-w", str(source)], capture_output=True, timeout=CONVERT_TIMEOUT_S)
            if result.stdout.strip():
                return result.stdout.decode("utf-8", errors="replace")
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if soffice:
            # A private profile dir lets conversions run while the user has LibreOffice open.
            subprocess.run([soffice, f"-env:UserInstallation=file://{tmp}/profile", "--headless",
                            "--convert-to", "txt:Text (encoded):UTF8", "--outdir", tmp, str(source)],
                           capture_output=True, timeout=CONVERT_TIMEOUT_S)
            converted = Path(tmp) / "resume.txt"
            if converted.exists():
                return converted.read_text(errors="replace")
    return _binary_strings(data)


def _decode(data: bytes) -> str:
    """UTF-8 when valid, else Latin-1 (older Windows exports), so accented names survive."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _clean(text: str) -> str:
    # Preserve lines so headings and adjacent resume entries stay distinct.
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_text(filename: str, data: bytes) -> str:
    """Return cleaned resume text, or an empty string if extraction fails."""
    try:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            text = _pdf_text(data)
        elif suffix == ".docx":
            text = _docx_text(data)
        elif suffix == ".rtf":
            text = rtf_to_text(_decode(data))
        elif suffix == ".odt":
            text = _odt_text(data)
        elif suffix in OFFICE_FORMATS:
            text = _office_text(filename, data)
        elif suffix in HTML_FORMATS:
            text = _html_text(data)
        elif suffix in IMAGE_FORMATS:
            text = ""  # read by the model's vision during extraction
        else:
            text = _decode(data)
        return _clean(text)
    except Exception:
        # The upload route can flag one unreadable file and keep the rest.
        return ""


def page_images(filename: str, data: bytes, max_pages: int = 3) -> list[tuple[str, bytes]]:
    """Images for files without a text layer: (mime type, bytes) per page."""
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_FORMATS:
        mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else f"image/{suffix[1:]}"
        return [(mime, data)]
    if suffix == ".pdf" and shutil.which("pdftoppm"):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "scan.pdf"
            source.write_bytes(data)
            subprocess.run(["pdftoppm", "-r", "130", "-png", "-l", str(max_pages), str(source), f"{tmp}/page"],
                           capture_output=True, timeout=CONVERT_TIMEOUT_S)
            return [("image/png", p.read_bytes()) for p in sorted(Path(tmp).glob("page*.png"))]
    return []


def needs_ocr(filename: str, text: str) -> bool:
    return len(text) < MIN_TEXT_CHARS and Path(filename).suffix.lower() in IMAGE_FORMATS | {".pdf"}
