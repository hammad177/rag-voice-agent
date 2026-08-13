"""
Wraps a persistent ChromaDB collection with OpenAI embeddings.
Handles adding, querying, and removing chunks by source document.
"""

import chromadb
from chromadb.utils import embedding_functions


class VectorStore:
    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        openai_api_key: str,
        embedding_model: str,
    ):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_api_key,
            model_name=embedding_model,
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )

    def add_chunks(self, chunks: list[str], source_name: str) -> None:
        if not chunks:
            return
        ids = [f"{source_name}::{i}" for i in range(len(chunks))]
        metadatas = [{"source": source_name} for _ in chunks]
        self.collection.add(documents=chunks, ids=ids, metadatas=metadatas)

    def delete_source(self, source_name: str) -> None:
        """Remove all chunks belonging to a given source document (used on re-ingest)."""
        self.collection.delete(where={"source": source_name})

    def query(self, query_text: str, top_k: int = 4) -> list[tuple[str, dict]]:
        results = self.collection.query(query_texts=[query_text], n_results=top_k)
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        return list(zip(docs, metadatas))
