import json
import re
from pathlib import Path
from pypdf import PdfReader
from collections import Counter


def load_pdf(path):
    """Read one PDF and return a list of pages.
    Each page = {"text": ..., "source": file name, "page": page number}
    """
    path = Path(path)
    reader = PdfReader(path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""   # empty string if page has no text (image page)
        if text.strip():                   # skip empty pages
            pages.append({
                "text": text,
                "source": path.name,
                "page": page_number,
            })
    return pages


def load_all_pdfs(folder):
    """Read every PDF inside a folder (works for any PDFs, not tied to our files)."""
    all_pages = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        try:
            all_pages.extend(load_pdf(pdf_path))
        except Exception as e:             # one broken file shouldn't stop the rest
            print(f"Could not read {pdf_path.name}: {e}")
    return all_pages


def find_repeated_lines(pages, min_ratio=0.5):
    """Find lines that appear on many pages of the same file (headers/footers).
    Works per file: a line is 'repeated' if it appears on >= min_ratio of that file's pages.
    """
    pages_by_source = {}
    for p in pages:
        pages_by_source.setdefault(p["source"], []).append(p)

    repeated = {}
    for source, source_pages in pages_by_source.items():
        counter = Counter()
        for p in source_pages:
            # set() so a line is counted once per page
            lines = {normalize_line(l) for l in p["text"].split("\n") if l.strip()}
            counter.update(lines)
        threshold = max(3, int(len(source_pages) * min_ratio))
        repeated[source] = {line for line, c in counter.items() if c >= threshold}
    return repeated


def normalize_line(line):
    """Replace digits with # so 'Page 3' and 'Page 4' look the same."""
    return re.sub(r"\d+", "#", line.strip())


def clean_text(text, repeated_lines=None):
    """Clean one page of text."""
    repeated_lines = repeated_lines or set()

    # 1. remove header/footer lines
    lines = [l.strip() for l in text.split("\n")]
    lines = [l for l in lines if l and normalize_line(l) not in repeated_lines]

    # 2. rebuild paragraphs: join a line to the previous one only if the
    #    previous line was cut in the middle of a sentence
    paragraphs = []
    for line in lines:
        starts_new = bool(re.match(r"^(•|⚫|-|\d+[\.\)]\s|[a-z]-\s)", line))
        prev_ended = paragraphs and re.search(r"[.:;!?؟]$", paragraphs[-1])
        if not paragraphs or starts_new or prev_ended:
            paragraphs.append(line)
        else:
            paragraphs[-1] += " " + line

    text = "\n\n".join(paragraphs)

    # 3. collapse extra spaces
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

def clean_pages(pages):
    repeated = find_repeated_lines(pages)
    cleaned = []
    for p in pages:
        new_text = clean_text(p["text"], repeated.get(p["source"], set()))
        if not new_text:  # page was only header/footer -> drop it (it has no content)
            continue
        cleaned.append({**p, "text": new_text})
    return cleaned


def split_into_units(text, max_size):
    """Split text into small units (paragraphs, or sentences if a paragraph is too long)."""
    units = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_size:
            units.append(paragraph)
        else:
            # paragraph too long -> split on sentence ends
            sentences = re.split(r"(?<=[.!?؟])\s+", paragraph)
            for s in sentences:
                # a single huge sentence: hard cut as a last resort
                while len(s) > max_size:
                    units.append(s[:max_size])
                    s = s[max_size:]
                if s:
                    units.append(s)
    return units


def chunk_text(text, chunk_size=800, overlap=150):
    """Split one text into chunks of ~chunk_size characters.
    Consecutive chunks share ~overlap characters so context is not lost at the boundaries.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    units = split_into_units(text, chunk_size)
    chunks = []
    current = ""

    for unit in units:
        if current and len(current) + len(unit) + 1 > chunk_size:
            chunks.append(current)
            # start the next chunk with the tail of the previous one (the overlap)
            tail = current[-overlap:]
            # don't start in the middle of a word
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = tail + " " + unit
        else:
            current = (current + " " + unit).strip()

    if current:
        chunks.append(current)
    return chunks


def prepare_documents(folder, chunk_size=800, overlap=150, min_chars=50):
    pages = clean_pages(load_all_pdfs(folder))

    documents = []
    for p in pages:
        for i, chunk in enumerate(chunk_text(p["text"], chunk_size, overlap)):
            if len(chunk) < min_chars:      # too short to carry meaning
                continue
            documents.append({
                "id": f'{p["source"]}_p{p["page"]}_c{i}',
                "text": chunk,
                "source": p["source"],
                "page": p["page"],
                "chunk_index": i,
            })
    return documents
 

if __name__ == "__main__":
    docs = prepare_documents("data/raw")
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(docs)} chunks to data/chunks.json")