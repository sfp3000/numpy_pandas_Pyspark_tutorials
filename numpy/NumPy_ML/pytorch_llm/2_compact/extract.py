"""Step 1: extract and clean text from PDFs into data/corpus.txt (PyMuPDF reads the PDFs)."""
import re
import sys
import unicodedata
from pathlib import Path

import pymupdf

PDF_DIRS = [r"C:\saad\pycharmWorkspace\books\pdfs", r"C:\saad\Learning\P\Python"]
OUT = Path(__file__).parent / "data" / "corpus.txt"
MAX_MB = 100
MIN_PAGE_CHARS = 200  # shorter pages are usually covers, blanks or scanned images


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("�", "")  # U+FFFD: glyphs the PDF couldn't map
    text = re.sub(r"-\n(?=[a-z])", "", text)    # re-join words hyphenated across lines
    text = re.sub(r"[^\S\n]+", " ", text)       # collapse spaces and tabs
    text = re.sub(r"(?m)^ ?\d+ ?$", "", text)   # drop lines that are only a page number
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "".join(c for c in text if c.isprintable() or c == "\n").strip()


def pdf_text(path):
    with pymupdf.open(path) as doc:
        pages = (clean(page.get_text()) for page in doc)
        return "\n\n".join(p for p in pages if len(p) >= MIN_PAGE_CHARS)


def main():
    sys.stdout.reconfigure(errors="replace")  # PDF names can contain characters the console can't show
    OUT.parent.mkdir(exist_ok=True)
    seen, size, count = set(), 0, 0
    paths = (p for d in PDF_DIRS for p in sorted(Path(d).rglob("*.pdf")))
    with OUT.open("w", encoding="utf-8") as f:
        for path in paths:
            key = (path.name.lower(), path.stat().st_size)  # skip duplicate copies
            if key in seen:
                continue
            seen.add(key)
            try:
                text = pdf_text(path)
            except Exception as e:
                print(f"skipped {path.name}: {e}")
                continue
            if text:
                f.write(text + "\n\n")
                size += len(text.encode())
                count += 1
                print(f"{count:5d}  {size / 2**20:7.1f} MB  {path.name}")
            if size >= MAX_MB * 2**20:
                break
    print(f"wrote {OUT} ({size / 2**20:.1f} MB from {count} PDFs)")


if __name__ == "__main__":
    main()
