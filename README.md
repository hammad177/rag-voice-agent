# Voice Document Agent

A command-line RAG agent: drop PDFs into `documents/`, ask questions by
text or voice, get answers grounded in those documents — spoken back
when you asked by voice.

## How it works

1. On startup, every PDF in `documents/` is checked against a local
   manifest (`data/ingested_files.json`) that stores a content hash per
   file. Only new or changed files are re-parsed, chunked, and embedded.
2. Text is extracted with `pypdf` and split into overlapping,
   boundary-aware chunks using LangChain's `RecursiveCharacterTextSplitter`.
3. Chunks are embedded with OpenAI (`text-embedding-3-small`) and stored
   in a local persistent ChromaDB collection.
4. Each question retrieves the top-matching chunks, builds a grounded
   prompt, and sends it to `gpt-4o-mini`.
5. Voice questions are captured via microphone with automatic
   silence-detection (stops ~2s after you finish speaking) and
   transcribed with Google's free speech recognition API. Voice answers
   are spoken back using OpenAI's streaming `gpt-4o-mini-tts`.

## Project structure

```
voice-doc-agent/
├── main.py                  # VoiceDocAgent orchestrator + CLI loop
├── config.py                 # all settings in one place
├── core/
│   ├── document_loader.py     # PDF -> text
│   ├── chunker.py              # text -> overlapping chunks (LangChain)
│   ├── vector_store.py         # ChromaDB + OpenAI embeddings wrapper
│   ├── ingestion_manager.py    # dedup + orchestrates ingestion
│   ├── rag_engine.py           # retrieval + prompt + LLM call
│   ├── audio_recorder.py       # mic capture with auto-stop on silence
│   ├── speech_to_text.py       # Google speech recognition
│   └── text_to_speech.py       # OpenAI streaming TTS + playback
├── documents/                 # put your PDFs here (gitignored)
├── data/                       # chroma_db/ + manifest (auto-created, gitignored)
├── requirements.txt
└── .env.example
```

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. System audio library (needed by `pyaudio`/`speech_recognition`):
   - **macOS**: `brew install portaudio`
   - **Ubuntu/Debian**: `sudo apt install portaudio19-dev python3-pyaudio`
   - **Windows**: usually works out of the box

3. Copy `.env.example` to `.env` and add your OpenAI key:

   ```bash
   cp .env.example .env
   ```

4. Drop one or more PDF files into `documents/`.

5. Run it:
   ```bash
   python main.py
   ```

## Notes

- Re-running the app only re-ingests files that are new or have changed
  content (tracked by SHA-256 hash), so restarting is cheap.
- To force a full re-ingest, delete `data/ingested_files.json` and
  `data/chroma_db/`.
- Speech-to-text uses Google's free API (no OpenAI cost); text-to-speech
  uses OpenAI's `gpt-4o-mini-tts`.
- `documents/` and `data/` are gitignored — each clone starts empty and
  rebuilds its own local vector store from whatever PDFs you add.
