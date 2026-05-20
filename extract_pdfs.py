import os
import json
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF
from pdf2image import convert_from_path
import pytesseract

PDF_DIR = "data/pdf"
OUT_DIR = "data/transcripts_pdf"
THUMB_DIR = "data/thumbnails"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(THUMB_DIR, exist_ok=True)


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def extract_text_from_page(doc, page_index):
    page = doc.load_page(page_index)
    text = page.get_text("text")
    if text and text.strip():
        return text

    # OCR fallback
    pix = page.get_pixmap()
    img_path = f"_tmp_page_{page_index}.png"
    pix.save(img_path)
    ocr_text = pytesseract.image_to_string(img_path)
    os.remove(img_path)
    return ocr_text


def chunk_text(text, max_chars=1200, overlap=200):
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks


def make_thumbnail(pdf_path, out_path):
    try:
        pages = convert_from_path(pdf_path, first_page=1, last_page=1)
        if pages:
            pages[0].save(out_path, "PNG")
            return out_path
    except Exception:
        return None
    return None


def process_pdf(pdf_path):
    fname = os.path.basename(pdf_path)
    base = os.path.splitext(fname)[0]
    out_path = os.path.join(OUT_DIR, base + ".json")

    print(f"[{timestamp()}] Processing PDF: {fname}")

    doc = fitz.open(pdf_path)

    metadata = doc.metadata or {}
    thumb_path = os.path.join(THUMB_DIR, base + ".png")
    thumb_rel = None
    if make_thumbnail(pdf_path, thumb_path):
        thumb_rel = thumb_path

    pages_out = []

    for i in range(len(doc)):
        raw_text = extract_text_from_page(doc, i)
        if not raw_text or not raw_text.strip():
            continue

        chunks = chunk_text(raw_text)
        for idx, chunk in enumerate(chunks):
            pages_out.append(
                {
                    "page_number": i + 1,
                    "chunk_index": idx,
                    "text": chunk,
                }
            )

    output = {
        "file": fname,
        "created_at": timestamp(),
        "metadata": {
            "title": metadata.get("title"),
            "author": metadata.get("author"),
            "subject": metadata.get("subject"),
            "keywords": metadata.get("keywords"),
            "creator": metadata.get("creator"),
            "producer": metadata.get("producer"),
            "thumbnail": thumb_rel,
        },
        "pages": pages_out,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[{timestamp()}] Saved PDF transcript: {out_path}")


if __name__ == "__main__":
    for fname in os.listdir(PDF_DIR):
        if fname.lower().endswith(".pdf"):
            pdf_path = os.path.join(PDF_DIR, fname)
            process_pdf(pdf_path)
    print(f"[{timestamp()}] All PDF files processed.")  