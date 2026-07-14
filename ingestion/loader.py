"""
ingestion/loader.py
-------------------
Load PDF and DOCX documents into a normalised list of page dicts.

Each page dict:
{
    "text": str,          # extracted text content
    "page": int,          # 1-indexed page number
    "source": str,        # absolute file path
    "has_images": bool,   # True if page contains embedded images
    "images": list[bytes] # raw PNG bytes of each embedded image (PDF only)
    "image_paths": list[str]  # persisted image file paths on disk
}

Images are saved to data/images/{doc_hash}/page_{N}/ for persistence
and downstream multimodal analysis.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from docx import Document

logger = logging.getLogger(__name__)

_IMAGE_DIR = os.getenv("IMAGE_DIR", "data/images")


def _save_images(
    image_bytes_list: list[bytes], source_path: str, page_num: int
) -> list[str]:
    """Save extracted images to disk and return absolute file paths.

    Images are stored at:
        data/images/{doc_hash}/page_{N}/img_{M}.png

    Args:
        image_bytes_list: List of raw image bytes.
        source_path:      Original document path (used for hashing).
        page_num:         1-indexed page number.

    Returns:
        List of absolute file paths to saved images.
    """
    if not image_bytes_list:
        return []

    doc_hash = hashlib.md5(os.path.abspath(source_path).encode()).hexdigest()[:10]
    page_dir = os.path.join(_IMAGE_DIR, doc_hash, f"page_{page_num}")
    os.makedirs(page_dir, exist_ok=True)

    paths: list[str] = []
    for idx, img_bytes in enumerate(image_bytes_list):
        # Skip tiny images (< 1KB — usually icons, bullets, decorations)
        if len(img_bytes) < 1024:
            continue
        img_path = os.path.join(page_dir, f"img_{idx}.png")
        try:
            with open(img_path, "wb") as f:
                f.write(img_bytes)
            paths.append(os.path.abspath(img_path))
        except Exception as e:
            logger.warning(f"Failed to save image {idx} from page {page_num}: {e}")

    return paths


def load_pdf(path: str | Path) -> list[dict[str, Any]]:
    """Load a PDF file page by page.

    Args:
        path: Absolute or relative path to the PDF file.

    Returns:
        List of page dicts with text, metadata, and embedded image bytes.
    """
    path = str(path)
    pages: list[dict[str, Any]] = []

    with fitz.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()

            # Extract embedded images as PNG bytes
            image_bytes: list[bytes] = []
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes.append(base_image["image"])
                except Exception as e:
                    logger.debug(f"Skipping unextractable image xref={xref}: {e}")

            # Persist images to disk for downstream multimodal analysis
            image_paths = _save_images(image_bytes, path, page_num)

            pages.append(
                {
                    "text": text,
                    "page": page_num,
                    "source": os.path.abspath(path),
                    "has_images": len(image_paths) > 0,
                    "images": image_bytes,
                    "image_paths": image_paths,
                }
            )

    return pages


def load_docx(path: str | Path) -> list[dict[str, Any]]:
    """Load a DOCX file.

    DOCX files don't have page boundaries accessible via python-docx,
    so each paragraph is collected and returned as a single "page".

    Args:
        path: Absolute or relative path to the DOCX file.

    Returns:
        List with a single page dict containing all paragraph text.
    """
    path = str(path)
    doc = Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    full_text = "\n\n".join(paragraphs)

    return [
        {
            "text": full_text,
            "page": 1,
            "source": os.path.abspath(path),
            "has_images": False,
            "images": [],
            "image_paths": [],
        }
    ]


def load_document(path: str | Path) -> list[dict[str, Any]]:
    """Dispatch to the correct loader based on file extension.

    Args:
        path: Path to a PDF or DOCX file.

    Returns:
        List of page dicts.

    Raises:
        ValueError: If the file extension is not supported.
    """
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext in (".docx", ".doc"):
        return load_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {ext!r}. Supported: .pdf, .docx")
