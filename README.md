# LASU Assistant backend

## Setup

Use Python 3.10 or newer. From the project folder, create and activate a virtual environment, then install the pinned dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Provide `GOOGLE_API_KEY` or `GEMINI_API_KEY` through the local `.env` file or your host's secret environment-variable settings. Never commit real keys.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Server bind address. Set to `0.0.0.0` on a deployment host. |
| `PORT` | `8000` | Server port. The app reads the host-provided `PORT`. |
| `FRONTEND_ORIGIN` | empty | Comma-separated frontend origins allowed by CORS. `http://localhost:5173` is also always allowed for local development. Do not use `*`. |
| `DATABASE_PATH` | `lasu_chat_history.sqlite3` in the project folder | SQLite database file. A relative value is resolved from this project folder; missing parent folders are created. |
| `GOOGLE_API_KEY` or `GEMINI_API_KEY` | none | Required for Gemini embeddings and answers. Keep the value secret. |

Example `FRONTEND_ORIGIN` value: `https://assistant.example.edu,https://www.example.edu`.

## Rebuild the FAISS index

Put Markdown documents under `knowledge_base/knowledge_base`, set a Gemini key as described above, and run:

```bash
python build_faiss_index.py
```

The script finds the knowledge-base and `faiss_index` folders relative to its own file, so it can be launched from any working directory. It uses Gemini to create embeddings and saves the rebuilt index in the project’s `faiss_index` folder; rebuilding may use API quota and replaces the index there.

## Run locally

From the project folder, activate the virtual environment and run:

```bash
python main.py
```

Local defaults bind the API to `http://127.0.0.1:8000`. Check `http://127.0.0.1:8000/health` for `{"status":"ok"}`.

## Run on a deployment host

Set `HOST` to `0.0.0.0`, let the host provide `PORT`, set `FRONTEND_ORIGIN` to the deployed frontend origin(s), and configure the Gemini key as a secret. Use this start command:

```bash
python main.py
```
