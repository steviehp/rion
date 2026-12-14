"""PDF -> Markdown text for the Documents Import button (pypdf, text layer only, no OCR)."""
from __future__ import annotations

import io
import re

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 500


def _clean(page_text: str) -> str:
    t = page_text.replace("\r", "")
    t = re.sub(r"-\n(?=[a-z])", "", t)                 # re-join words hyphenated across lines
    paras = re.split(r"\n\s*\n", t)
    # inside a paragraph, line breaks are just the PDF's layout
    out = [re.sub(r"[ \t]*\n[ \t]*", " ", p).strip() for p in paras]
    return "\n\n".join(p for p in out if p)


def pdf_to_markdown(data: bytes) -> dict:
    """Returns {"title", "content", "pages"}. Raises ValueError for unreadable or image-only PDFs."""
    if len(data) > MAX_BYTES:
        raise ValueError("PDF is too big to import (max 20 MB)")
    if not data.startswith(b"%PDF"):
        raise ValueError("that file isn't a PDF")
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("this PDF is password-protected")
        total = len(reader.pages)
        texts = [_clean(reader.pages[i].extract_text() or "") for i in range(min(total, MAX_PAGES))]
        meta = reader.metadata
        title = str((meta.title if meta else "") or "").strip()
    except ValueError:
        raise
    except PdfReadError as e:
        raise ValueError(f"couldn't read this PDF ({e})") from None
    except Exception as e:                            # noqa: BLE001  a broken PDF trips pypdf in many ways
        raise ValueError(f"couldn't read this PDF ({type(e).__name__})") from None
    if not any(texts):
        raise ValueError("this PDF has no text layer (it's probably scanned images), so Rion can't read it yet")
    multi = len(texts) > 1
    parts = [(f"## Page {i}\n\n{t}" if multi else t) for i, t in enumerate(texts, 1) if t]
    note = f"\n\n*(Only the first {MAX_PAGES} of {total} pages were imported.)*" if total > MAX_PAGES else ""
    return {"title": title, "content": "\n\n".join(parts) + note + "\n", "pages": len(texts)}
