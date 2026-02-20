"""
PDF parsing and text cleaning utilities.
"""

import io
import re
from typing import Optional

from pypdf import PdfReader

from app.config import logger


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text content from a PDF file.

    Args:
        file_bytes: Raw bytes of the PDF file.

    Returns:
        Extracted text as a single string.

    Raises:
        ValueError: If the PDF cannot be read or contains no text.
    """
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text: list[str] = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages_text.append(text)
            else:
                logger.warning(f"Page {i + 1} yielded no text.")

        if not pages_text:
            raise ValueError("PDF contains no extractable text.")

        full_text = "\n\n".join(pages_text)
        logger.info(
            f"Extracted {len(full_text)} chars from {len(reader.pages)} page(s)."
        )
        return full_text

    except ValueError:
        raise
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        raise ValueError(f"Could not read PDF: {e}") from e


def clean_text(text: str) -> str:
    """
    Normalize and clean extracted text.

    - Collapses multiple whitespace / newlines
    - Strips non-printable characters
    - Trims leading/trailing whitespace
    """
    # Remove non-printable characters (keep newlines & tabs temporarily)
    text = re.sub(r"[^\S \n\t]+", " ", text)
    # Collapse multiple blank lines into double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple spaces
    text = re.sub(r"[ \t]+", " ", text)
    # Strip each line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return text.strip()


def parse_resume(file_bytes: bytes) -> str:
    """
    Full pipeline: extract text from PDF and clean it.

    Args:
        file_bytes: Raw bytes of the resume PDF.

    Returns:
        Clean, normalized resume text.
    """
    raw_text = extract_text_from_pdf(file_bytes)
    cleaned = clean_text(raw_text)
    logger.info(f"Parsed resume: {len(cleaned)} chars after cleaning.")
    return cleaned


def parse_text_input(text: Optional[str]) -> str:
    """
    Clean a plain-text input (e.g. job description pasted by user).

    Args:
        text: Raw text input.

    Returns:
        Cleaned text.

    Raises:
        ValueError: If text is empty or None.
    """
    if not text or not text.strip():
        raise ValueError("Text input is empty.")
    return clean_text(text)
