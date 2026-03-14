"""
utils/file_reader.py
--------------------
Extract plain text from any supported upload type.
Keeps all file I/O here so core modules never touch raw bytes.

Supported:
  PDF   → PyMuPDF (fitz)
  TXT   → raw UTF-8 decode
  Audio → temp file + Groq Whisper (via utils.llm.transcribe)
"""

import os
import tempfile

import fitz  # PyMuPDF

from utils.llm import transcribe

# Audio extensions handled by this module
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac"}


def read_pdf(uploaded_file) -> str:
    """Extract text from all pages of a PDF UploadedFile."""
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(pages)


def read_txt(uploaded_file) -> str:
    """Decode a plain-text UploadedFile as UTF-8."""
    return uploaded_file.read().decode("utf-8", errors="ignore")


def read_audio(uploaded_file) -> str:
    """
    Write audio bytes to a temp file, transcribe via Groq Whisper, clean up.
    Returns the transcript text.
    """
    ext = os.path.splitext(uploaded_file.name)[-1].lower() or ".mp3"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    try:
        return transcribe(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def read_uploaded(uploaded_file) -> str:
    """
    Dispatch to the correct reader based on file extension.
    Falls back to UTF-8 text decode for unknown types.

    Raises:
        ValueError — if the file cannot be read at all.
    """
    name = uploaded_file.name.lower()
    ext  = os.path.splitext(name)[-1]

    if ext == ".pdf":
        return read_pdf(uploaded_file)

    if ext == ".txt" or ext == ".md":
        return read_txt(uploaded_file)

    if ext in AUDIO_EXTENSIONS:
        return read_audio(uploaded_file)

    # Generic fallback — try plain text
    try:
        return uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        raise ValueError(f"Cannot read file '{uploaded_file.name}': {exc}") from exc
