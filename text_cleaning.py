# text_cleaning.py

import re


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_page_artifacts(text: str) -> str:
    # Remove common page markers, numbers, etc. Tune as needed.
    text = re.sub(r"\bPage\s+\d+\b", " ", text)
    text = re.sub(r"\b\d+\s*/\s*\d+\b", " ", text)  # 12/345
    return text


def remove_ocr_garbage(text: str) -> str:
    # Remove repeated symbols, weird sequences, non-ASCII noise
    text = re.sub(r"[=_]{2,}", " ", text)
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E]", " ", text)
    return text


def clean_text_basic(text: str) -> str:
    text = normalize_whitespace(text)
    text = remove_page_artifacts(text)
    text = remove_ocr_garbage(text)
    return text.strip()
