"""
Document parsing module for PDF and TXT files.

Supports two formats as required:
- PDF: Extracted via PyPDF2 (page-by-page text extraction)
- TXT: Plain text with multi-encoding fallback (utf-8 → latin-1 → cp1252)
"""
import logging
from pathlib import Path
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)


def parse_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file.

    Iterates through all pages and concatenates extracted text.
    Logs a warning for pages that yield no text (e.g., scanned images).

    Raises:
        ValueError: If no text could be extracted from any page.
    """
    try:
        reader = PdfReader(file_path)
        text_parts = []

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                text_parts.append(text)
            else:
                logger.warning(
                    f"No text extracted from page {page_num + 1} of {file_path}"
                )

        full_text = "\n\n".join(text_parts)

        if not full_text.strip():
            raise ValueError(
                f"No text could be extracted from PDF: {file_path}. "
                "The PDF may contain only scanned images."
            )

        logger.info(
            f"Parsed PDF: {Path(file_path).name} "
            f"({len(reader.pages)} pages, {len(full_text)} chars)"
        )
        return full_text

    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Error parsing PDF {file_path}: {e}")
        raise


def parse_txt(file_path: str) -> str:
    """
    Extract text from a TXT file with encoding fallback.

    Tries UTF-8 first, then falls back to Latin-1 and CP1252
    to handle various text file encodings gracefully.

    Raises:
        ValueError: If the file is empty or cannot be decoded.
    """
    path = Path(file_path)

    for encoding in ["utf-8", "latin-1", "cp1252"]:
        try:
            text = path.read_text(encoding=encoding)
            if text.strip():
                logger.info(
                    f"Parsed TXT: {path.name} "
                    f"(encoding={encoding}, {len(text)} chars)"
                )
                return text
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Could not decode text file: {file_path}")


def parse_document(file_path: str) -> str:
    """
    Parse a document based on its file extension.

    Args:
        file_path: Path to the document file.

    Returns:
        Extracted text content as a string.

    Raises:
        ValueError: If the format is unsupported or parsing fails.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    parsers = {
        ".pdf": parse_pdf,
        ".txt": parse_txt,
    }

    parser = parsers.get(ext)
    if parser is None:
        raise ValueError(
            f"Unsupported file format: '{ext}'. "
            f"Supported formats: {', '.join(parsers.keys())}"
        )

    return parser(file_path)
