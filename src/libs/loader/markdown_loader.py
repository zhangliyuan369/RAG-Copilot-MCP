"""Plain-text and Markdown document loader."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader


class MarkdownLoader(BaseLoader):
    """Load Markdown or plain-text files without external parsing dependencies."""

    SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() not in self.SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported text file type: {path.suffix}")

        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")

        if not text.strip():
            raise ValueError(f"Document is empty: {path}")

        doc_hash = self._compute_file_hash(path)
        metadata: Dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "markdown" if path.suffix.lower() in {".md", ".markdown"} else "text",
            "doc_hash": doc_hash,
        }
        title = self._extract_title(text)
        if title:
            metadata["title"] = title

        return Document(id=f"doc_{doc_hash[:16]}", text=text, metadata=metadata)

    @staticmethod
    def _compute_file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8192), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _extract_title(text: str) -> str | None:
        for line in text.splitlines()[:30]:
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip() or None
        for line in text.splitlines():
            if line.strip():
                return line.strip()[:200]
        return None


__all__ = ["MarkdownLoader"]
