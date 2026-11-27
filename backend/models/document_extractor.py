from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import fitz
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PDF_EXTENSIONS = {".pdf"}


@dataclass
class ExtractedPage:
    page_number: int
    image: Image.Image
    width: int
    height: int
    words: list[str]
    boxes: list[list[int]]  # Normalized 0..1000 [x0, y0, x1, y1]
    text_source: Literal["pdf_text", "rapidocr", "none"]


@lru_cache(maxsize=1)
def _get_ocr_engine() -> RapidOCR:
    return RapidOCR()


def _clamp_box(x0: float, y0: float, x1: float, y1: float, width: float, height: float) -> list[int]:
    if width <= 0 or height <= 0:
        return [0, 0, 0, 0]
    nx0 = max(0, min(1000, int(1000 * x0 / width)))
    ny0 = max(0, min(1000, int(1000 * y0 / height)))
    nx1 = max(nx0, min(1000, int(1000 * x1 / width)))
    ny1 = max(ny0, min(1000, int(1000 * y1 / height)))
    return [nx0, ny0, nx1, ny1]


def _extract_words_from_rapidocr(image: Image.Image) -> tuple[list[str], list[list[int]]]:
    ocr = _get_ocr_engine()
    img_np = np.array(image)
    result, _ = ocr(img_np)

    if not result:
        return [], []

    width, height = image.size
    words: list[str] = []
    boxes: list[list[int]] = []

    for entry in result:
        poly, text, _conf = entry
        tokens = str(text).strip().split()
        if not tokens:
            continue

        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)

        if len(tokens) == 1:
            words.append(tokens[0])
            boxes.append(_clamp_box(x0, y0, x1, y1, width, height))
            continue

        # Split line box horizontally across tokens proportional to character count
        total_chars = max(1, sum(len(tok) for tok in tokens))
        span_w = max(1.0, x1 - x0)
        cursor_x = float(x0)

        for tok in tokens:
            tok_w = span_w * (len(tok) / total_chars)
            words.append(tok)
            boxes.append(_clamp_box(cursor_x, y0, cursor_x + tok_w, y1, width, height))
            cursor_x += tok_w

    return words, boxes


def _extract_pdf_page_words(page: fitz.Page) -> tuple[list[str], list[list[int]]]:
    rect = page.rect
    raw_words = page.get_text("words")
    words: list[str] = []
    boxes: list[list[int]] = []

    for item in raw_words:
        x0, y0, x1, y1, word = item[:5]
        clean_word = str(word).strip()
        if not clean_word:
            continue
        words.append(clean_word)
        boxes.append(_clamp_box(x0, y0, x1, y1, rect.width, rect.height))

    return words, boxes


def extract_document_pages(
    file_path: str,
    max_pages: int = 5,
    dpi: int = 150,
) -> list[ExtractedPage]:
    """Extract rendered RGB page images and normalized [0..1000] word boxes from PDF or image."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        image = Image.open(path).convert("RGB")
        words, boxes = _extract_words_from_rapidocr(image)
        return [
            ExtractedPage(
                page_number=1,
                image=image,
                width=image.width,
                height=image.height,
                words=words,
                boxes=boxes,
                text_source="rapidocr" if words else "none",
            )
        ]

    if ext in PDF_EXTENSIONS:
        pages: list[ExtractedPage] = []
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        with fitz.open(str(path)) as doc:
            page_limit = min(len(doc), max_pages) if max_pages > 0 else len(doc)
            for idx in range(page_limit):
                page = doc[idx]
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                words, boxes = _extract_pdf_page_words(page)
                if words:
                    text_source: Literal["pdf_text", "rapidocr", "none"] = "pdf_text"
                else:
                    words, boxes = _extract_words_from_rapidocr(image)
                    text_source = "rapidocr" if words else "none"

                pages.append(
                    ExtractedPage(
                        page_number=idx + 1,
                        image=image,
                        width=image.width,
                        height=image.height,
                        words=words,
                        boxes=boxes,
                        text_source=text_source,
                    )
                )
        return pages

    raise ValueError(f"Unsupported file type '{ext}'. Supported: JPG, PNG, PDF")
