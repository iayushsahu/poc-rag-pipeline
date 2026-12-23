"""Multi-format document loader supporting TXT, MD, PDF, JSON, and CSV files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.logger import get_logger
from src.schemas import Document

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".pdf", ".json", ".csv"})


class DocumentLoader:
    """Loads supported files from a file path or directory into Document objects."""

    def __init__(self, supported_extensions: frozenset[str] = SUPPORTED_EXTENSIONS) -> None:
        self.supported_extensions = frozenset(ext.lower() for ext in supported_extensions)

    def load(self, path: str | Path) -> list[Document]:
        """Load a single file or recursively load all supported files in a directory."""
        target = Path(path).resolve()
        if not target.exists():
            raise FileNotFoundError(f"Document path does not exist: {target}")

        if target.is_file():
            return self.load_file(target)

        documents: list[Document] = []
        files = sorted(
            p
            for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in self.supported_extensions
        )

        if not files:
            logger.warning("No supported files found in %s", target)
            return documents

        for file_path in files:
            docs = self.load_file(file_path, root_dir=target)
            documents.extend(docs)

        logger.info("Loaded %d document(s) from %d file(s) in %s", len(documents), len(files), target)
        return documents

    def load_file(self, file_path: Path, root_dir: Path | None = None) -> list[Document]:
        """Load a single supported file."""
        suffix = file_path.suffix.lower()
        if suffix not in self.supported_extensions:
            raise ValueError(
                f"Unsupported file extension '{suffix}' for {file_path}. "
                f"Supported: {sorted(self.supported_extensions)}"
            )

        rel_source = (
            str(file_path.relative_to(root_dir))
            if root_dir and file_path.is_relative_to(root_dir)
            else file_path.name
        )

        base_metadata = {
            "source": rel_source,
            "file_name": file_path.name,
            "file_type": suffix.lstrip("."),
        }

        if suffix in {".txt", ".md"}:
            return self._load_text(file_path, base_metadata)
        if suffix == ".pdf":
            return self._load_pdf(file_path, base_metadata)
        if suffix == ".json":
            return self._load_json(file_path, base_metadata)
        if suffix == ".csv":
            return self._load_csv(file_path, base_metadata)

        raise ValueError(f"No loader registered for extension: {suffix}")

    def _load_text(self, file_path: Path, base_metadata: dict) -> list[Document]:
        content = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            return []
        return [Document(content=content, metadata=dict(base_metadata))]

    def _load_pdf(self, file_path: Path, base_metadata: dict) -> list[Document]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "pypdf is required to load PDF files. Install it with `pip install pypdf`."
            ) from exc

        reader = PdfReader(str(file_path))
        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            metadata = {**base_metadata, "page": page_num}
            docs.append(Document(content=text, metadata=metadata))
        return docs

    def _load_json(self, file_path: Path, base_metadata: dict) -> list[Document]:
        raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return []
        data = json.loads(raw)
        formatted = json.dumps(data, indent=2, ensure_ascii=False)
        return [Document(content=formatted, metadata=dict(base_metadata))]

    def _load_csv(self, file_path: Path, base_metadata: dict) -> list[Document]:
        with file_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            rows: list[str] = []
            for row in reader:
                line = " | ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip())
                if line:
                    rows.append(line)
        if not rows:
            return []
        return [Document(content="\n".join(rows), metadata=dict(base_metadata))]
