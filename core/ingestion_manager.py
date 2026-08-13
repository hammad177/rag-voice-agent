"""
Scans the documents folder, and ingests any PDF that is new or
has changed since the last run. A JSON manifest maps filename ->
content hash, so unchanged files are skipped on every app restart.
"""

import json
import hashlib
from pathlib import Path

from core.document_loader import DocumentLoader
from core.chunker import TextChunker
from core.vector_store import VectorStore


class IngestionManager:
    def __init__(
        self,
        documents_dir: str,
        manifest_path: str,
        loader: DocumentLoader,
        chunker: TextChunker,
        vector_store: VectorStore,
    ):
        self.documents_dir = Path(documents_dir)
        self.manifest_path = Path(manifest_path)
        self.loader = loader
        self.chunker = chunker
        self.vector_store = vector_store
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            with open(self.manifest_path, "r") as f:
                return json.load(f)
        return {}

    def _save_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2)

    @staticmethod
    def _file_hash(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            h.update(f.read())
        return h.hexdigest()

    def ingest_all(self) -> None:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        pdf_files = sorted(self.documents_dir.glob("*.pdf"))

        if not pdf_files:
            print(f"No PDF files found in '{self.documents_dir}/'. Add some and rerun.")
            return

        new_or_updated = 0
        for pdf_path in pdf_files:
            name = pdf_path.name
            file_hash = self._file_hash(pdf_path)

            if self.manifest.get(name) == file_hash:
                print(f"  Skipping '{name}' (already ingested, unchanged).")
                continue

            if name in self.manifest:
                print(f"  '{name}' has changed since last run — re-ingesting.")
                self.vector_store.delete_source(name)

            print(f"  Ingesting '{name}'...")
            text = self.loader.load(pdf_path)
            if not text.strip():
                print(f"    Warning: no extractable text in '{name}', skipping.")
                continue

            chunks = self.chunker.chunk(text)
            self.vector_store.add_chunks(chunks, source_name=name)
            self.manifest[name] = file_hash
            new_or_updated += 1
            print(f"    Added {len(chunks)} chunks.")

        self._save_manifest()
        print(f"Ingestion complete. {new_or_updated} new/updated file(s) processed.")
