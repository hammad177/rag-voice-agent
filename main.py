"""
Voice Document Agent
---------------------
On startup, ingests any new/changed PDFs from documents/ into ChromaDB.
Then lets the user ask questions by text or voice. Answers are always
printed; voice questions also get a spoken answer via streaming TTS.
"""

import asyncio
from openai import OpenAI, AsyncOpenAI

from config import settings
from core.document_loader import DocumentLoader
from core.chunker import TextChunker
from core.vector_store import VectorStore
from core.ingestion_manager import IngestionManager
from core.rag_engine import RAGEngine
from core.audio_recorder import AudioRecorder
from core.speech_to_text import SpeechToText
from core.text_to_speech import TextToSpeech


class VoiceDocAgent:
    def __init__(self):
        if not settings.OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
            )

        # Sync client — used for embeddings + chat completions
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        # Async client — used for streaming TTS
        self.async_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

        self.vector_store = VectorStore(
            persist_dir=settings.CHROMA_DB_DIR,
            collection_name=settings.COLLECTION_NAME,
            openai_api_key=settings.OPENAI_API_KEY,
            embedding_model=settings.EMBEDDING_MODEL,
        )

        self.ingestion_manager = IngestionManager(
            documents_dir=settings.DOCUMENTS_DIR,
            manifest_path=settings.MANIFEST_PATH,
            loader=DocumentLoader(),
            chunker=TextChunker(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP),
            vector_store=self.vector_store,
        )

        self.rag_engine = RAGEngine(
            client=self.client,
            vector_store=self.vector_store,
            chat_model=settings.CHAT_MODEL,
            top_k=settings.TOP_K,
        )

        self.recorder = AudioRecorder(pause_threshold=settings.PAUSE_THRESHOLD)
        self.stt = SpeechToText(self.recorder.recognizer)
        self.tts = TextToSpeech(
            self.async_client,
            model=settings.TTS_MODEL,
            voice=settings.TTS_VOICE,
            instructions=settings.TTS_INSTRUCTIONS,
        )

    def setup(self) -> None:
        print("=" * 55)
        print(" Voice Document Agent")
        print("=" * 55)
        print("\nChecking documents folder for new or updated PDFs...")
        self.ingestion_manager.ingest_all()

    def _get_text_query(self) -> str:
        return input("\nType your question: ").strip()

    def _get_voice_query(self) -> str:
        audio = self.recorder.listen()
        print("Transcribing...")
        query = self.stt.transcribe(audio)
        if not query:
            print("Sorry, I couldn't understand that.")
        else:
            print(f"You said: {query}")
        return query

    def _print_answer(self, answer: str, sources: list[str]) -> None:
        print(f"\nAnswer: {answer}")
        if sources:
            print(f"Sources: {', '.join(sources)}")

    def run(self) -> None:
        self.setup()

        while True:
            print("\n" + "-" * 55)
            print("1) Ask by text")
            print("2) Ask by voice")
            print("3) Quit")
            choice = input("Choose an option: ").strip().lower()

            if choice in ("3", "q", "quit", "exit"):
                print("Goodbye!")
                break

            if choice == "1":
                query = self._get_text_query()
                is_voice = False
            elif choice == "2":
                query = self._get_voice_query()
                is_voice = True
            else:
                print("Invalid option, try again.")
                continue

            if not query:
                print("Empty query, try again.")
                continue

            print("Thinking...")
            answer, sources = self.rag_engine.answer(query)
            self._print_answer(answer, sources)

            if is_voice:
                asyncio.run(self.tts.speak(answer))


if __name__ == "__main__":
    agent = VoiceDocAgent()
    agent.run()
