# AI-Powered Investor Intelligence Platform

<img width="1906" height="945" alt="RAGproject" src="https://github.com/user-attachments/assets/5024af81-e07e-47ed-a4ab-a40c439522f2" />

This repository contains the Python backend for an AI-powered Investor Intelligence Platform: annual report ingestion, hybrid semantic + keyword search, KPI extraction with Gemini, a RAG chatbot, and PostgreSQL-based KPI storage.

It runs entirely on free services: Gemini's free tier for the LLM, local embeddings (fastembed), and PostgreSQL with the pgvector extension (a Docker container locally, Neon when deployed).

## Prerequisites

* Python 3.12+
* UV Package Manager
* Docker (for the local PostgreSQL + pgvector database)
* A Gemini API key from [Google AI Studio](https://aistudio.google.com)

## Setup

### 1. Install UV

#### Windows

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

#### macOS/Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create and activate a virtual environment

```bash
uv venv
```

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill it in. At minimum set `GEMINI_API_KEY` and `GEMINI_MODEL`
(run `python check_gemini.py` to list the model names your key can use).

Never commit `.env`: it holds your API key.

### 5. Start the database

```bash
docker compose up -d
docker compose ps        # wait until the db container shows "healthy"
```

### 6. Check the setup (optional but recommended)

```bash
python check_gemini.py                  # Gemini key, model and structured output
python smoke_test.py                    # database, pgvector, embeddings, chunking, search
python check_retrieval.py Apple 2024    # is the KPI information retrievable?
```

`smoke_test.py` ingests the first PDF it finds in `data/raw_pdfs/`. Name PDFs like `2024_Apple.pdf`
(`<year>_<company>.pdf`). The first run downloads the embedding model (about 130 MB).

### 7. Run the application

```bash
uvicorn app:app --reload
```

Open http://localhost:8000. Upload a report from the dashboard, then ask questions in the chatbot.
API documentation is at http://localhost:8000/docs.

To ingest reports from the command line instead:

```bash
python -m ingestion.ingest_documents
```

## Project Features

* Annual Report Upload & Processing (PDF to markdown to size-capped chunks)
* KPI Extraction using Gemini (one targeted search per KPI)
* Hybrid Search: pgvector similarity + PostgreSQL full-text, merged with Reciprocal Rank Fusion
* RAG-based Chatbot
* PostgreSQL KPI Storage
* Investor Insights Dashboard
* Modular Architecture

## Technology Stack

* **Backend:** FastAPI, Python 3.12
* **LLM:** Google Gemini (free tier, OpenAI-compatible API)
* **Embeddings:** fastembed (`BAAI/bge-small-en-v1.5`, runs locally on CPU)
* **Database and vector search:** PostgreSQL + pgvector
* **Deployment:** Docker, Hugging Face Spaces, Neon (see [DEPLOYMENT.md](DEPLOYMENT.md))
* **Package management:** UV

## Project Structure

```
app.py                       FastAPI app and startup
routes/                      /api/upload, /api/chat, dashboard and health routes
ingestion/                   PDF -> markdown, chunking, ingestion pipeline
embeddings/                  local fastembed embeddings
vectorstore/                 pgvector store + retriever, table setup (create_index.py)
llm/                         Gemini client
rag/                         KPI extraction, retrieval debugging
database/                    PostgreSQL connection, tables, KPI storage
smoke_test.py, check_*.py    setup verification scripts
```

## Key Settings

All settings go in `.env` (see `.env.example`).

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini access |
| `GEMINI_FALLBACK_MODELS` | Backup models tried automatically when the main one is overloaded or rate limited |
| `POSTGRES_*` or `DATABASE_URL` | Database (use `DATABASE_URL` for a hosted database) |
| `EMBEDDING_DIM` | Vector size, must match the embedding model (384 by default) |
| `CHAT_TOP_K` | Report chunks sent to the model per question (default 8) |
| `UPLOAD_ENABLED`, `UPLOAD_API_KEY` | Disable uploads or protect them with a key on a public deployment |

If you change the embedding model, drop the `document_chunks` table and re-ingest your PDFs.

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for a free deployment with Hugging Face Spaces, Neon and GitHub Actions.