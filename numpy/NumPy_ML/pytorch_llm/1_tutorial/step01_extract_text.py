"""
===============================================================================
 STEP 1 of 8:  TURN YOUR PDF FILES INTO ONE BIG TEXT FILE
===============================================================================

WHAT THIS STEP DOES
    A language model learns from plain text, not from PDF files. So the very
    first job is to open each PDF, pull the text out of every page, clean it
    up, and glue everything into one file:  data/corpus.txt

    The word "corpus" just means "the collection of text we train on".

WHY CLEANING MATTERS
    Text that comes out of a PDF is messy:
      * Words broken across lines with a hyphen:   "transfor-\nmer"
      * Page numbers sitting alone on a line:      "\n 42 \n"
      * Runs of spaces and tabs from the layout
      * Strange characters for symbols the PDF could not map to letters
      * Empty pages, covers, and scanned pages that are pictures, not text
    The model would happily learn all this junk, so we remove what we can.

LIBRARIES
    Reading a PDF is not a math problem, so we use a library for it:
    PyMuPDF (imported as "pymupdf"). Steps 1-3 get the text ready with plain
    Python; from step 4 on, the model is built with PyTorch.

HOW TO RUN
    Edit PDF_DIRS below, then:   python step01_extract_text.py
    Next step:                   step02_tokenizer.py
===============================================================================
"""
import re
import sys
import unicodedata
from pathlib import Path

import pymupdf

# --- Settings you can change ------------------------------------------------
# Folders to search (sub-folders are included).
PDF_DIRS = [r"C:\saad\pycharmWorkspace\books\pdfs", r"C:\saad\Learning\P\Python"]

# Where the result goes: a "data" folder next to this script.
OUT = Path(__file__).parent / "data" / "corpus.txt"

# Stop after this many megabytes of text. 100 MB is already far more than a
# small NumPy model can read in a day, so there is no point extracting more.
MAX_MB = 100

# Pages with fewer characters than this are skipped. They are usually covers,
# blank pages, or scanned pictures (which contain no real text).
MIN_PAGE_CHARS = 200


def clean(text):
    """Tidy up the raw text of one PDF page."""

    # 1. Unicode normalization. The same letter can be stored in several ways
    #    (for example the single character "ﬁ" versus the two letters "fi").
    #    NFKC turns all such variants into one standard form.
    text = unicodedata.normalize("NFKC", text)

    # 2. U+FFFD is the "replacement character" (it often shows as a box or "?").
    #    It appears when the PDF uses a symbol that has no known meaning.
    text = text.replace("\ufffd", "")

    # 3. Re-join words that were split at the end of a line: "transfor-\nmer".
    #    The (?=[a-z]) part means "only if the next line starts with a small
    #    letter", so a real dash before a new sentence is left alone.
    text = re.sub(r"-\n(?=[a-z])", "", text)

    # 4. Replace any run of spaces or tabs with one space.
    #    [^\S\n] means "whitespace that is not a newline".
    text = re.sub(r"[^\S\n]+", " ", text)

    # 5. Remove lines that contain only a number (page numbers).
    #    (?m) makes ^ and $ match at the start and end of every line.
    text = re.sub(r"(?m)^ ?\d+ ?$", "", text)

    # 6. Never more than one empty line in a row.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 7. Drop invisible control characters, but keep newlines.
    text = "".join(c for c in text if c.isprintable() or c == "\n")
    return text.strip()


def pdf_text(path):
    """Return the cleaned text of a whole PDF, skipping near-empty pages."""
    with pymupdf.open(path) as doc:
        pages = [clean(page.get_text()) for page in doc]
    good_pages = [p for p in pages if len(p) >= MIN_PAGE_CHARS]
    # A blank line between pages keeps them apart.
    return "\n\n".join(good_pages)


def main():
    # PDF file names can contain characters the Windows console cannot show;
    # print a "?" for those instead of crashing.
    sys.stdout.reconfigure(errors="replace")
    OUT.parent.mkdir(exist_ok=True)

    # Many folders hold several copies of the same book. We treat two files
    # with the same name and the same size as duplicates and read only one.
    seen = set()
    total_bytes = 0
    pdf_count = 0

    # A "generator": it walks the folders lazily, one PDF at a time.
    all_pdfs = (p for folder in PDF_DIRS for p in sorted(Path(folder).rglob("*.pdf")))

    with OUT.open("w", encoding="utf-8") as out_file:
        for path in all_pdfs:
            key = (path.name.lower(), path.stat().st_size)
            if key in seen:
                continue
            seen.add(key)

            # Some PDFs are damaged or password-protected. We skip them
            # instead of letting one bad file stop the whole run.
            try:
                text = pdf_text(path)
            except Exception as error:
                print(f"skipped {path.name}: {error}")
                continue

            if text:
                out_file.write(text + "\n\n")
                total_bytes += len(text.encode("utf-8"))
                pdf_count += 1
                print(f"{pdf_count:5d} PDFs  {total_bytes / 2**20:7.1f} MB  {path.name}")

            if total_bytes >= MAX_MB * 2**20:
                break

    print(f"\nDone: {OUT}  ({total_bytes / 2**20:.1f} MB of text from {pdf_count} PDFs)")


if __name__ == "__main__":
    main()
