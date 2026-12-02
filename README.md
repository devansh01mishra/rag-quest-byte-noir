# Hyper-RAG

Hyper-RAG is a Retrieval-Augmented Generation (RAG) web application for document-based research, grounded question answering, and source-cited knowledge exploration.

## Project Documentation

- [`docs/RAG_ARCHITECTURE.md`](docs/RAG_ARCHITECTURE.md): system design, data flow, algorithms, interfaces, and deployment plan.
- [`docs/PROJECT_TRACE.md`](docs/PROJECT_TRACE.md): implementation status, decisions, validation record, and rules for tracking future changes.

## Architecture

Hyper-RAG is organized into three team-owned layers connected through FastAPI:

```text
Hyper-RAG/
├── document_processing/       # Member 1: upload, extraction, preprocessing, chunking
├── retrieval_engine/          # Member 2: embeddings, vector_store, retriever, context_builder
├── generation/                # Member 3: Gemini LLM client, prompts, answer pipeline
│   ├── llm.py
│   ├── prompts.py
│   └── answer.py
├── frontend/                  # Member 3: Classic minimalist HTML/CSS/JS interface
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── backend/
│   └── main.py                # Member 3: FastAPI server & module integration
├── tests/
│   ├── test_generation.py
│   ├── test_backend.py
│   └── test_frontend.py
├── requirements.txt
└── README.md
```

### Module Responsibilities (Member 3)

- `generation/llm.py`: Reusable Google Gemini client built on the official `google-genai` SDK with environment-based configuration, temperature/token limits, timeout handling, and structured error mapping.
- `generation/prompts.py`: Context-grounded prompt builder that separates system instructions, retrieved context (`<retrieved_context>`), conversation history (`<conversation_history>`), and the user question (`<user_question>`).
- `generation/answer.py`: End-to-end answer-generation pipeline that handles empty retrieval results, constructs grounded prompts, invokes Gemini, and preserves verified source metadata.
- `backend/main.py`: FastAPI integration layer connecting the frontend, `document_processing`, `retrieval_engine`, and `generation` modules. When Member 1 or Member 2 modules are not yet present, clear HTTP `503` / `501` integration messages identify the missing interfaces without fabricating data.
- `frontend/`: Minimalist three-part UI (sidebar, chat area, composer) built with pure HTML, CSS, and Vanilla JavaScript.

## Installation

1. Ensure Python 3.10+ is installed.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Setup

Create a `.env` file in the project root (do not commit actual keys):

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DB_NAME=hyper_rag
```

### Configuration Options

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key read from environment |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model ID used for generation |
| `GEMINI_TEMPERATURE` | No | `0.2` | Sampling temperature (`0.0` to `2.0`) |
| `GEMINI_MAX_OUTPUT_TOKENS` | No | `2048` | Maximum tokens generated per response |
| `GEMINI_TIMEOUT_SECONDS` | No | `60.0` | Request timeout in seconds |
| `MONGODB_URI` | No | — | MongoDB Atlas connection string (`conversations` & `documents` persistence; uses in-memory fallback when unset) |
| `MONGODB_DB_NAME` | No | `hyper_rag` | Target MongoDB database name |
| `CORS_ORIGINS` | No | `*` | Comma-separated allowed CORS origins |

## Running the FastAPI Server

Start the backend from the repository root:

```bash
python -m uvicorn backend.main:app --reload
```

## Accessing the Frontend

With the FastAPI server running, open the web interface in your browser:

- `http://127.0.0.1:8000/app` (or `http://127.0.0.1:8000/ui`)

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Application health, module readiness, and supported file formats |
| `POST` | `/api/chat` | Retrieve context, generate a grounded Gemini answer, and save conversation history |
| `POST` | `/api/upload` | Upload one or more documents through Member 1's `document_processing` pipeline |
| `GET` | `/api/history` | List saved conversations |
| `DELETE` | `/api/history/{conversation_id}` | Delete a conversation by ID |
| `GET` | `/api/documents` | List uploaded documents |
| `DELETE` | `/api/documents/{document_id}` | Delete a document where supported by processing/storage modules |

## Running Tests

All unit, backend integration, and frontend checks run without requiring a live Gemini API key:

```bash
python -m pytest -v
```
