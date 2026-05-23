# Arabic Voice-to-Voice Library Assistant

An Arabic voice assistant for book discovery and library recommendations. The project combines a FastAPI backend, a React/Vite frontend, OpenAI speech services, a local Ollama language model, and a FAISS semantic search index built from the local book catalog.

The assistant can listen to Arabic speech in the browser, send text turns to the backend, retrieve relevant books from `books.json`, and answer conversationally with book titles, categories, and shelf locations.

<img width="1920" height="1200" alt="Screenshot 2026-04-29 161438_032232" src="https://github.com/user-attachments/assets/b6f95d80-86cd-4593-a7d9-582d3b94a9f2" />


## Features

- Arabic voice-first assistant UI built with React and Vite.
- FastAPI backend with REST endpoints and WebSocket events.
- OpenAI speech-to-text and text-to-speech integration.
- Local LLM responses through Ollama.
- FAISS retrieval over a 404-book catalog.
- Arabic prompt/instruction file for library-specific behavior.
- Optional single-process deployment where FastAPI serves the built React app.

## Project Structure

```text
.
|-- api_server.py                  # FastAPI API and static React hosting
|-- arabic_v2v_openai.py           # Voice assistant orchestration
|-- build_faiss_index_updated.py   # Builds the FAISS book index
|-- test_faiss_updated.py          # Manual semantic-search tester
|-- books.json                     # Book catalog source data
|-- books.faiss                    # Generated FAISS index
|-- books_metadata.pkl             # Generated FAISS metadata
|-- lm_instructions.md             # Arabic assistant instructions
|-- README_API.md                  # Existing API notes
`-- react/                         # React/Vite frontend
    |-- src/
    |-- public/
    `-- package.json
```

## Requirements

- Python 3.10+
- Node.js and npm
- Ollama running locally
- An Ollama model available locally, default: `llama3.1-8b-custom`
- OpenAI API key for STT/TTS
- A working microphone for voice input

Python packages used by the backend include:

```powershell
pip install fastapi "uvicorn[standard]" pydantic faiss-cpu sentence-transformers
pip install requests ollama sounddevice numpy rich psutil torch silero-vad websockets
pip install arabic-reshaper python-bidi
```

Depending on your OS and audio device, `sounddevice` may require additional system audio drivers.

## Environment Variables

At minimum, set your OpenAI API key before running the backend:

```powershell
$env:OPENAI_API_KEY="your_openai_api_key"
```

Common optional settings:

```powershell
$env:OLLAMA_HOST="http://localhost:11434"
$env:OLLAMA_MODEL="llama3.1-8b-custom"
$env:V2V_TTS_ENABLED="true"
$env:V2V_RAG_ENABLED="true"
$env:V2V_RAG_TOP_K="3"
$env:V2V_RAG_MIN_SCORE="0.30"
$env:V2V_SYSTEM_INSTRUCTIONS_FILE="lm_instructions.md"
```

Frontend/API settings:

```powershell
$env:V2V_FRONTEND_ORIGINS="http://localhost:5173,http://127.0.0.1:5173"
$env:VITE_DEV_API_TARGET="http://127.0.0.1:8000"
```

The React app defaults to the `/api` backend prefix. You can override it with:

```powershell
$env:VITE_API_BASE_URL="http://127.0.0.1:8000/api"
$env:VITE_WS_BASE_URL="ws://127.0.0.1:8000/api/ws/events"
```

## Run the Backend

Start Ollama first and make sure the configured model is available:

```powershell
ollama list
```

Then run FastAPI:

```powershell
uvicorn api_server:app --host 127.0.0.1 --port 8000 --reload
```

Health check:

```powershell
curl http://127.0.0.1:8000/api/health
```

The API is available through both root routes and `/api` routes. The React app uses `/api`.

## Run the Frontend

```powershell
cd react
npm install
npm run dev
```

Open the Vite URL shown in the terminal, usually:

```text
http://localhost:5173
```

During development, Vite proxies `/api` and `/api/ws/events` to `http://127.0.0.1:8000`.

## Build and Serve as One App

Build the React frontend:

```powershell
cd react
npm run build
cd ..
```

Then start FastAPI:

```powershell
uvicorn api_server:app --host 127.0.0.1 --port 8000
```

FastAPI will serve files from `react/dist` and continue exposing the API under `/api`.

## API Endpoints

Main endpoints:

```text
GET  /api/health
GET  /api/status
GET  /api/metrics
GET  /api/config
POST /api/system/start
POST /api/system/stop
POST /api/system/restart
POST /api/system/interrupt
POST /api/turn/text
POST /api/turn/text/async
WS   /api/ws/events
```

Example text turn:

```powershell
curl -X POST http://127.0.0.1:8000/api/turn/text/async `
  -H "Content-Type: application/json" `
  -d "{\"text\":\"Recommend a book about self development\"}"
```

## Book Search and FAISS

`books.json` is the source catalog. The generated index files are:

```text
books.faiss
books_metadata.pkl
```

Rebuild the index after changing the catalog:

```powershell
python build_faiss_index_updated.py
```

Manually test semantic retrieval:

```powershell
python test_faiss_updated.py
```

The embedding model used for the index is:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

## CLI Mode

The original terminal voice assistant can still run directly:

```powershell
python arabic_v2v_openai.py
```

## Preparing for GitHub

Before publishing this repository, do not commit local secrets or generated dependency folders.

Recommended files/folders to exclude:

```text
APIKEY.txt
__pycache__/
*.pyc
react/node_modules/
react/dist/
.env
.venv/
```

Consider whether to commit the generated FAISS files:

```text
books.faiss
books_metadata.pkl
```

If the catalog is public and you want smaller commits, exclude them and ask users to rebuild the index with `python build_faiss_index_updated.py`. If you want the app to work immediately after cloning, keep them in the repository.

## Notes

- `lm_instructions.md` controls the assistant's Arabic personality and book recommendation rules.
- `README_API.md` contains additional backend-specific notes and curl examples.
- The browser speech recognition hook depends on browser support for Arabic speech input.
- The backend hides the raw OpenAI API key from `/api/config` and only reports whether it is configured.
