# Hyper-RAG 2.0

Hyper-RAG 2.0 is a **Universal Data Intelligence & Investigation Platform** built on MongoDB, FastAPI, Google Gemini, and vanilla HTML/CSS/JavaScript. It automatically detects, inspects, indexes, retrieves, and cross-correlates evidence across databases, spreadsheets, emails, documents, structured exports, and ZIP archives with auditable citations.

## Project Documentation

- [`docs/RAG_ARCHITECTURE.md`](docs/RAG_ARCHITECTURE.md): system design, Universal Ingestion Engine, Database Connectivity Engine, MongoDB 7-collection architecture, Hybrid Retrieval Engine, and security controls.
- [`docs/PROJECT_TRACE.md`](docs/PROJECT_TRACE.md): implementation timeline, Architecture Decision Records (ADRs), and validation log.

## Architecture

```text
Hyper-RAG/
├── data_ingestion/            # Universal ingestion: file_detector, pdf/document/spreadsheet/email/json/archive loaders, ingestion_manager
├── database_engine/           # Read-only DB engine: sqlite/mysql/postgres adapters, static sql_dump_parser, schema_inspector, relationship_mapper, query_executor
├── retrieval_engine/          # Hybrid engine: 10-route query_router, vector/structured/hybrid retrievers, context_builder, evidence_validator, citation_manager
├── document_processing/       # Chunking, preprocessing, models, upload compatibility helpers
├── generation/                # Google Gemini client, mode-aware grounded prompts, citation filtering
├── backend/
│   ├── main.py                # FastAPI server, tenant isolation, auth/rate-limiting, REST APIs
│   └── mongo_store.py         # 7-collection MongoDB PlatformStore + Atlas Vector Search / in-memory fallback
├── frontend/                  # 4-theme minimalist UI with upload stages/retry, schema inspector modal, retrieval badges, structured evidence cards
├── tests/
│   ├── test_generation.py
│   ├── test_backend.py
│   ├── test_document_processing.py
│   ├── test_sql_retrieval.py
│   ├── test_frontend.py
│   └── test_hyper_rag_v2.py
├── requirements.txt
└── README.md
```

### Key Platform Capabilities

- **Universal Data Ingestion (`data_ingestion/`)**: Magic-byte + content detection supporting PDF (with optional OCR hook), DOCX, TXT, MD, CSV, XLSX/XLS (preserving workbook/sheet/headers/row numbers/types), JSON/NDJSON, XML (blocking DOCTYPE/ENTITY), HTML, EML/MBOX/(optional MSG) with recursive attachment extraction, SQLite `.db`/`.sqlite`, static `.sql` dumps, and safe ZIP archives (traversal & bomb guards), tracked through an 8-stage job lifecycle with retry support.
- **Database Connectivity Engine (`database_engine/`)**: Read-only SQLite (`?mode=ro` + `set_authorizer`), safe static `.sql` dump parsing, optional MySQL/PostgreSQL read-only inspection, automatic table/column/PK/FK/relationship mapping, and `SELECT`-only validated query execution with audit logging.
- **MongoDB 7-Collection Store (`backend/mongo_store.py`)**: Workspace-isolated persistence across `sources`, `documents`, `chunks`, `database_schemas`, `structured_records`, `ingestion_jobs`, and `conversations`, supporting MongoDB Atlas `$vectorSearch` when `MONGODB_VECTOR_INDEX` is configured.
- **Intelligent Hybrid Retrieval (`retrieval_engine/`)**: 10-route query classification (`DATABASE_SCHEMA`, `DATABASE_ANALYTICS`, `ENTITY_LOOKUP`, `RELATIONAL_INVESTIGATION`, `DOCUMENT_SEARCH`, `DOCUMENT_SUMMARY`, `EMAIL_SEARCH`, `SPREADSHEET_ANALYSIS`, `HYBRID_SEARCH`, `MULTI_SOURCE_INVESTIGATION`) combining deterministic SQL queries with vector/semantic retrieval.

### API Endpoints

- `GET /`: Health check and supported extensions.
- `POST /api/upload`: Universal multi-format upload with 8-stage ingestion job tracking.
- `POST /api/chat`: Routed hybrid/structured/vector retrieval + grounded Gemini generation (`retrieval_mode`, `route`, verified citations).
- `GET /api/sources`: List tenant-isolated ingested sources and ingestion statistics.
- `GET /api/schemas`, `GET /api/schemas/{source_id}`: Inspect discovered database schemas, columns, keys, relationships, and row counts.
- `POST /api/databases/connect`: Connect and inspect read-only external SQLite/MySQL/PostgreSQL URIs (redacting credentials).
- `GET /api/jobs`, `GET /api/jobs/{job_id}`, `POST /api/jobs/{job_id}/retry`: Track and retry ingestion jobs.
- `GET /api/history`, `DELETE /api/history/{id}`, `GET /api/documents`, `DELETE /api/documents/{id}`: Conversation and document management.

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
| `RAG_SQLITE_PATH` | No | — | Optional path(s) or directory of SQLite `.db` files for read-only SQL retrieval |
| `RAG_SQLITE_DIR` | No | `.rag/databases` | Directory where uploaded `.db` files are stored for SQL retrieval |
| `MONGODB_VECTOR_INDEX` | No | — | Optional MongoDB Atlas Vector Search index name for `$vectorSearch` |
| `API_AUTH_TOKEN` | No | — | Optional Bearer token required for `/api/*` requests when set |
| `API_RATE_LIMIT_PER_MINUTE` | No | `120` | Sliding-window per-client/tenant request limit (`0` disables) |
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
