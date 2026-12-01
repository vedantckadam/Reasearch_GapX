import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_PYMUPDF_TRIED = False
_FITZ_MODULE: Optional[Any] = None
_PYMUPDF_ERROR: Optional[str] = None


def _get_pymupdf() -> Optional[Any]:
    """
    Lazily imports PyMuPDF without crashing application startup if native C
    extensions (e.g., _mupdf.pyd) are blocked by Windows Application Control.
    """
    global _PYMUPDF_TRIED, _FITZ_MODULE, _PYMUPDF_ERROR
    if _PYMUPDF_TRIED:
        return _FITZ_MODULE

    _PYMUPDF_TRIED = True
    try:
        import pymupdf as fitz
        _FITZ_MODULE = fitz
        return _FITZ_MODULE
    except Exception as primary_err:
        try:
            import fitz  # type: ignore[no-redef]
            _FITZ_MODULE = fitz
            return _FITZ_MODULE
        except Exception as fallback_err:
            _PYMUPDF_ERROR = f"{primary_err}; {fallback_err}"
            logger.warning(
                "PyMuPDF could not be loaded (%s). Falling back to pure-Python pypdf.",
                primary_err,
            )
            _FITZ_MODULE = None
            return None


def _extract_with_pypdf(file_path: str) -> str:
    import pypdf

    text_parts = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extracts text from a given PDF file using PyMuPDF, falling back to pure-Python
    pypdf when PyMuPDF native extensions are unavailable or blocked.

    Args:
        file_path (str): The absolute or relative path to the PDF file.

    Returns:
        str: The extracted text.
    """
    fitz = _get_pymupdf()
    if fitz is not None:
        try:
            text_parts = []
            with fitz.open(file_path) as doc:
                for page in doc:
                    text_parts.append(page.get_text())
            return "".join(text_parts)
        except Exception as fitz_err:
            logger.warning("PyMuPDF failed to extract '%s' (%s); trying pypdf fallback.", file_path, fitz_err)

    try:
        return _extract_with_pypdf(file_path)
    except Exception as e:
        raise ValueError(f"Failed to extract text from PDF: {str(e)}")
