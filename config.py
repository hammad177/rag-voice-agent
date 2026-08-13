from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # OpenAI
    OPENAI_API_KEY: str
    CHAT_MODEL: str = "gpt-4o-mini"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    TTS_MODEL: str = "gpt-4o-mini-tts"
    TTS_VOICE: str = "coral"
    TTS_INSTRUCTIONS: str = "Speak in a clear and friendly tone."
    PAUSE_THRESHOLD: float = 2.0

    # --- Paths ---
    DOCUMENTS_DIR: str = "documents"
    CHROMA_DB_DIR: str = "data/chroma_db"
    MANIFEST_PATH: str = "data/ingested_files.json"
    TEMP_AUDIO_PATH: str = "data/_temp_input.wav"

    # --- Vector store / chunking ---
    COLLECTION_NAME: str = "documents"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K: int = 4

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
