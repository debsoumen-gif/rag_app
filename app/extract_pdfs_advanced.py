import os
import json
from pathlib import Path
from datetime import datetime

import fitz  # PyMuPDF
from tqdm import tqdm


from pypdf import PdfReader
import pytesseract
from PIL import Image



try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

# ---------------- CONFIG ----------------
PDF_INPUT_DIR = Path("data/pdf")
OUTPUT_DIR = Path("data/transcripts_pdf")
CHUNK_SIZE = 500          # characters per chunk
USE_OCR = True            # fallback to OCR if no text on page
DETECT_CHAPTERS = True    # simple heading detection
MIN_TEXT_LEN = 20         # pages with less than this are considered "empty"
# ----------------------------------------


def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    return " ".join(text.replace("\u0000", " ").split())


def split_into_chunks(text: str, chunk_size: int):
    """
    Sentence-aware-ish chunking: try to break on '.', '!', '?' near boundaries.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        # try to move end backward to nearest sentence boundary
        boundary = max(
            text.rfind(".", start, end),
            text.rfind("!", start, end),
            text.rfind("?", start, end),
        )
        if boundary == -1 or boundary <= start + chunk_size * 0.4:
            boundary = end
        else:
            boundary += 1  # include the punctuation

        chunk = text[start:boundary].strip()
        if chunk:
            chunks.append(chunk)
        start = boundary

    return chunks


def detect_heading(text: str) -> bool:
    """
    Very simple heading detection:
    - short line
    - mostly uppercase
    - no long sentences
    """
    stripped = text.strip()
    if len(stripped) < 5 or len(stripped) > 120:
        return False
    # if many uppercase letters and few periods, likely a heading
    upper_ratio = sum(c.isupper() for c in stripped) / max(len(stripped), 1)
    if upper_ratio > 0.5 and stripped.count(".") <= 1:
        return True
    return False


def ocr_page(page) -> str:
    if not OCR_AVAILABLE:
        return ""
    pix = page.get_pixmap(dpi=200)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    text = pytesseract.image_to_string(img)
    return text


def validate_page_text(text: str) -> bool:
    return len(text.strip()) >= MIN_TEXT_LEN


def process_pdf(pdf_path: Path):
    doc = fitz.open(pdf_path)
    metadata = doc.metadata or {}
    out = {
        "file": pdf_path.name,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metadata": {
            "title": metadata.get("title", "") or "",
            "author": metadata.get("author", "") or "",
            "subject": metadata.get("subject", "") or "",
            "keywords": metadata.get("keywords", "") or "",
            "creator": metadata.get("creator", "") or "",
            "producer": metadata.get("producer", "") or "",
            "thumbnail": None,
        },
        "pages": [],
    }

    page_iter = tqdm(range(len(doc)), desc=f"Processing {pdf_path.name}", unit="page")

    for page_index in page_iter:
        page = doc.load_page(page_index)
        text = page.get_text("text") or ""
        text = clean_text(text)

        # OCR fallback if page is basically empty
        if USE_OCR and not validate_page_text(text):
            ocr_txt = ocr_page(page)
            ocr_txt = clean_text(ocr_txt)
            if validate_page_text(ocr_txt):
                text = ocr_txt

        if not validate_page_text(text):
            # log empty/invalid page but still include as empty
            out["pages"].append({
                "page_number": page_index + 1,
                "chunk_index": 0,
                "text": "",
                "uid": f"{pdf_path.stem}_p{page_index+1}_c0",
                "is_heading": False,
            })
            continue

        # chunking
        chunks = split_into_chunks(text, CHUNK_SIZE)
        for ci, chunk in enumerate(chunks):
            uid = f"{pdf_path.stem}_p{page_index+1}_c{ci}"
            is_heading = False
            if DETECT_CHAPTERS and ci == 0:
                # only first chunk per page considered for heading detection
                is_heading = detect_heading(chunk)

            out["pages"].append({
                "page_number": page_index + 1,
                "chunk_index": ci,
                "text": chunk,
                "uid": uid,
                "is_heading": is_heading,
            })

    return out


def validate_pdf_json(obj: dict, path: Path) -> bool:
    ok = True
    if "file" not in obj or "pages" not in obj:
        print(f"❌ {path.name}: missing 'file' or 'pages'")
        return False
    if not isinstance(obj["pages"], list):
        print(f"❌ {path.name}: 'pages' is not a list")
        return False
    for p in obj["pages"]:
        if "page_number" not in p or "chunk_index" not in p or "text" not in p:
            print(f"❌ {path.name}: invalid page entry {p}")
            ok = False
    return ok


def main():
    ensure_dirs()
    pdf_files = sorted(PDF_INPUT_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {PDF_INPUT_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF(s) in {PDF_INPUT_DIR}")

    for pdf_path in pdf_files:
        try:
            data = process_pdf(pdf_path)
        except Exception as e:
            print(f"❌ Error processing {pdf_path.name}: {e}")
            continue

        out_path = OUTPUT_DIR / (pdf_path.stem + ".json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # validate written JSON
        if validate_pdf_json(data, out_path):
            print(f"✔ Saved and validated: {out_path}")
        else:
            print(f"⚠ Validation issues in: {out_path}")

    print("\n🎉 Done. Advanced PDF extraction complete.")


if __name__ == "__main__":
    main()
