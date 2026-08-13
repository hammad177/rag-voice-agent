"""Retrieves relevant chunks and generates a grounded answer via the LLM."""

from openai import OpenAI
from core.vector_store import VectorStore


class RAGEngine:
    SYSTEM_PROMPT = (
        "You are a helpful assistant that answers questions using only the "
        "provided document context. If the answer is not contained in the "
        "context, say plainly that you don't have enough information in the "
        "documents. Keep answers clear and concise."
    )

    def __init__(
        self, client: OpenAI, vector_store: VectorStore, chat_model: str, top_k: int = 4
    ):
        self.client = client
        self.vector_store = vector_store
        self.chat_model = chat_model
        self.top_k = top_k

    def _build_user_prompt(self, query: str, retrieved: list[tuple[str, dict]]) -> str:
        context = "\n\n".join(
            f"[Source: {meta.get('source', 'unknown')}]\n{doc}"
            for doc, meta in retrieved
        )
        return (
            f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer clearly and concisely."
        )

    def answer(self, query: str) -> tuple[str, list[str]]:
        retrieved = self.vector_store.query(query, top_k=self.top_k)

        if not retrieved:
            return "I couldn't find any relevant information in the documents.", []

        user_prompt = self._build_user_prompt(query, retrieved)
        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer_text = response.choices[0].message.content.strip()
        sources = sorted({meta.get("source", "unknown") for _, meta in retrieved})
        return answer_text, sources
