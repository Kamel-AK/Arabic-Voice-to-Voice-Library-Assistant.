# Arabic V2V FastAPI Backend

Install API dependencies:

```powershell
pip install fastapi "uvicorn[standard]" pydantic faiss-cpu sentence-transformers
```

Run the backend:

```powershell
uvicorn api_server:app --host 127.0.0.1 --port 8000 --reload
```

React connects through the `/api` prefix:

```text
http://127.0.0.1:8000/api
ws://127.0.0.1:8000/api/ws/events
```

The original root routes still work too, for example `/health` and `/ws/events`.

Allowed frontend origins are read from `V2V_FRONTEND_ORIGINS` as a comma-separated list.
Defaults:

```text
http://localhost:3000
http://localhost:5173
http://127.0.0.1:3000
http://127.0.0.1:5173
```

FAISS/RAG is enabled by default when these files exist:

```text
books.faiss
books_metadata.pkl
```

RAG settings:

```powershell
$env:V2V_RAG_ENABLED="true"
$env:V2V_RAG_TOP_K="3"
$env:V2V_RAG_MIN_SCORE="0.30"
$env:V2V_RAG_TITLE_MATCH_THRESHOLD="0.72"
```

The backend treats specific availability questions differently from recommendation requests. For example, "Is Atomic Habits available?" checks book titles directly and answers unavailable if no title match exists; "recommend books about habits" uses semantic FAISS search.

LLM answer instructions are loaded from:

```text
lm_instructions.md
```

Use another instruction file if needed:

```powershell
$env:V2V_SYSTEM_INSTRUCTIONS_FILE="lm_instructions.md"
```

Short answer tuning:

```powershell
$env:V2V_OLLAMA_NUM_PREDICT="95"
```

Book-related replies go through the LLM with FAISS context injected before the user turn. The model should answer conversationally while mentioning the book title, category, and shelf location from the FAISS result. If a requested book is not in the index, it should say the book is not currently available in the library.

Rebuild the FAISS index after changing `books.json`:

```powershell
python build_faiss_index_updated.py
```

Manual checks:

```powershell
curl http://127.0.0.1:8000/api/health
curl -X POST http://127.0.0.1:8000/api/system/start
curl http://127.0.0.1:8000/api/status
curl -X POST http://127.0.0.1:8000/api/system/interrupt
curl -X POST http://127.0.0.1:8000/api/system/stop
```

Text turn:

```powershell
curl -X POST http://127.0.0.1:8000/api/turn/text/async `
  -H "Content-Type: application/json" `
  -d "{\"text\":\"رشح لي كتاب عن تطوير الذات\"}"
```

Run the React frontend during development:

```powershell
cd react
npm install
npm run dev
```

Vite proxies `/api` and `/api/ws/events` to `http://127.0.0.1:8000` by default. To serve the built React app from FastAPI in one process:

```powershell
cd react
npm run build
cd ..
uvicorn api_server:app --host 127.0.0.1 --port 8000
```

The classic CLI entrypoint still works:

```powershell
python arabic_v2v_openai.py
```
