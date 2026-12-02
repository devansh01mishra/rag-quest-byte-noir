# Hyper-RAG Architecture

## Purpose

Hyper-RAG answers investigation questions from the Media Wave Interactive (MWI) dataset. Every factual answer must be grounded in retrieved evidence and use the dataset's required citation format:

- Documents: `[DOC: <filename>#p<page>]`
- SQLite: `[SQL: <table>:<primary_key>]`
- Logs: `[LOG: <filename>:<line_number>]`
- Emails: `[EMAIL: <email_id>]`
- Slack: `[SLACK: <message_id>]`

The project uses retrieval-augmented generation (RAG), not model training. The dataset is indexed into a searchable evidence store. At question time, only the most relevant evidence is given to Gemini.

## Current Status

| Area | Status | Notes |
| --- | --- | --- |
| Frontend | Implemented | Vanilla HTML, CSS, and JavaScript in `frontend/`. |
| FastAPI backend | Implemented | Routes and integration adapters exist in `backend/main.py`. |
| Gemini generation | Implemented | `generation/` builds grounded prompts and calls Gemini. |
| Document processing | Implemented | Citation-preserving readers, chunking, upload handling, and `.db` SQLite persistence exist. |
| Retrieval engine | Implemented | Embedding clients (`gemini` / `local`), local vector store, hybrid RRF retrieval, read-only SQL retrieval, and context builder exist. |
| MongoDB Atlas persistence | Implemented | Conversations and uploaded document metadata persist in MongoDB Atlas (`backend/main.py`). |
| Dataset ingestion | In progress | Dataset is present locally; full extraction-to-storage ingestion is pending. |
| Hosted vector storage | Planned | MongoDB Atlas Vector Search is the intended hosted store. |

## System Flow

```text
MWI dataset or uploaded file
        |
        v
document_processing
  extract -> normalize -> cite -> chunk
        |
        v
retrieval_engine
  embed -> store -> hybrid search -> rerank -> build context
        |
        v
generation
  Gemini receives only retrieved evidence and writes a cited answer
        |
        v
FastAPI response -> frontend chat and source cards
```

## Module Boundaries

### `document_processing`

Responsible for converting raw source files into normalized source records and citation-safe chunks.

Planned files:

```text
document_processing/
  __init__.py
  extraction.py
  preprocessing.py
  chunking.py
  upload.py
  models.py
```

The existing backend detects `document_processing.upload` and calls one of these handler names: `handle_uploads`, `process_uploads`, `upload_documents`, `handle_upload`, `process_upload`, or `upload_file`. The implementation will expose `handle_uploads` as the stable batch interface.

### `retrieval_engine`

Responsible for embedding chunks, storing them, retrieving evidence, and preparing context for generation.

Planned files:

```text
retrieval_engine/
  __init__.py
  embeddings.py
  vector_store.py
  retriever.py
  sql_retriever.py
  context_builder.py
```

The existing backend accepts a module-level `retrieve_context`, `retrieve`, or `search` function from `retrieval_engine.retriever`. The implementation will expose `retrieve(query, top_k=5)`. It will return evidence dictionaries containing `text`, `source`, `document_id`, `chunk_id`, `score`, and citation metadata.

`retrieval_engine.context_builder.build_context(items, query=...)` will format the final evidence context supplied to Gemini.

### `generation`

Already implemented. It receives retrieved chunks, extracts their source metadata, creates the Gemini prompt, and returns the answer plus source references. It must not invent sources or answer from data outside its supplied context.

### `backend`

Already implemented. It exposes health, chat, upload, history, and document routes. It is the boundary between the browser and the processing/retrieval/generation modules.

## Canonical Data Model

All extractors will produce a `SourceRecord` equivalent to this shape:

```text
SourceRecord
  document_id: stable ID for the source document
  source_type: document | sql | log | email | slack
  source_name: original filename or logical source name
  text: searchable content
  citation: exact required citation string
  metadata:
    page, section, start_line, end_line,
    email_id, message_id, table, primary_key,
    timestamp, channel, title
```

Every `Chunk` inherits the source citation and adds:

```text
Chunk
  chunk_id: deterministic source-relative identifier
  text: chunk text with useful heading/context prefix
  citation: exact source citation or citation range
  metadata: source record metadata plus chunk boundaries
  content_hash: SHA-256 of normalized chunk text and source identity
```

No chunk may combine text from different sources. A chunk may never discard citation metadata.

## Extraction Rules

| Source type | Extraction unit | Citation rule |
| --- | --- | --- |
| PDF | page, heading, paragraph | Preserve page number. |
| DOCX, Markdown, TXT | heading and paragraph | Preserve filename and section when available. |
| JSON, CSV | logical record | Preserve record identifier and source filename. |
| Newline-delimited JSON | one JSON event per line | Preserve the original line number. |
| Email JSON | email or thread segment | Preserve `email_id`. |
| Slack JSON | message or thread segment | Preserve `message_id`. |
| Logs | contiguous event lines | Preserve start and end line numbers. |
| SQLite | one database row | Preserve table name and primary key. |

## Chunking Algorithm

### Algorithm Name

Structure-aware recursive chunking with bounded greedy packing.

### Why This Algorithm

The dataset has meaningful native boundaries: pages, headings, messages, log lines, and database rows. Splitting every fixed number of characters would separate evidence from its source context and make citations unreliable. The algorithm is deterministic, inexpensive, and repeatable.

### Procedure

1. Normalize whitespace and Unicode without changing semantic content.
2. Divide each source using native boundaries.
3. For long prose units, recursively split by heading, paragraph, sentence, then word boundary.
4. Greedily append consecutive units until the target size is reached.
5. Emit a chunk before its hard maximum is exceeded.
6. Add a short overlap only for long prose documents.
7. Attach the source metadata and exact citation to every emitted chunk.
8. Hash the normalized result for idempotent re-indexing.

### Initial Parameters

| Parameter | Value | Reason |
| --- | --- | --- |
| Prose target size | about 850 characters | Fits the local embedding model's input window while retaining focused evidence. |
| Prose hard maximum | about 1,050 characters | Prevents silent truncation during local embedding. |
| Prose overlap | about 125 characters | Preserves a thought crossing a paragraph boundary. |
| Email/Slack chunk | one message or coherent thread segment | Avoids duplicating conversation evidence. |
| Log chunk | one related event sequence | Keeps timestamps and adjacent cause/effect lines together. |
| SQLite chunk | one row | Maintains an exact table and primary-key citation. |

No overlap is applied to logs, emails, Slack messages, or SQL rows. Repeating those items would create duplicate evidence and confuse citation selection.

## Embeddings and Storage

An embedding is a numeric representation of a chunk's meaning. The same embedding model is used for both indexed chunks and user questions. This enables semantic retrieval, such as finding a payout approval when the user asks about who authorized a payment.

The embedding provider is isolated behind `retrieval_engine.embeddings` so its model can be changed without rewriting storage or retrieval code. The default development provider is the local `sentence-transformers/all-MiniLM-L6-v2` model, which produces 384-dimension vectors. Gemini embeddings remain an optional provider for a paid production configuration. The embedding model name and vector dimensions are configuration values, not hard-coded assumptions.

### Local Development

Local development may use a file-backed store for fast, repeatable testing. This is appropriate while building and evaluating the dataset pipeline.

The current local store writes to `.rag/index.json`, which is intentionally Git-ignored. It is a development store only; hosted deployment will replace it with managed storage.

### Hosted Deployment

MongoDB Atlas Vector Search will store the persistent hosted index. A stored vector document will contain:

```text
_id, document_id, chunk_id, text, embedding,
source_type, citation, metadata, content_hash, indexed_at
```

MongoDB also stores document metadata and conversation history. The deployed environment requires `MONGODB_URI`, `MONGODB_DB_NAME`, and a vector-search index that matches the embedding dimension.

## Retrieval Algorithm

### Algorithm Name

Hybrid retrieval with reciprocal-rank fusion (RRF), metadata preservation, and context budget selection.

### Procedure

1. Normalize the user question.
2. Create its embedding with the configured embedding provider.
3. Retrieve the top semantic candidates by vector similarity.
4. Retrieve the top lexical candidates by exact terms, names, identifiers, dates, and amounts.
5. Combine both ranked lists with reciprocal-rank fusion, using a fixed RRF constant of 60.
6. Remove duplicate chunks by `content_hash`.
7. Prefer evidence diversity when candidates are otherwise similarly ranked.
8. Select the best chunks that fit the configured Gemini context budget.
9. Preserve the original citation metadata without modification.

RRF is chosen because vector and lexical search scores use different scales. It combines their rankings without pretending that those scores are directly comparable.

### Structured SQL Retrieval

For SQLite `.db` sources (uploaded via `/api/upload` into `RAG_SQLITE_DIR` or configured via `RAG_SQLITE_PATH`), `retrieval_engine/sql_retriever.py` complements vector/lexical search with read-only SQL querying:

1. Discover available `.db` files and inspect non-internal tables, columns, and primary keys.
2. When the user submits a `SELECT` / `WITH` query directly, or asks an analytical question overlapping table/column names, validate or generate a single read-only `SELECT` query.
3. Enforce read-only safety via SQL validation (blocking mutating keywords, stacked statements, and comments), SQLite URI `?mode=ro`, and a `set_authorizer` callback restricted to `SELECT` / `READ` / `FUNCTION` / `RECURSIVE`.
4. Support structured SQL `metadata_filters` (`table`, column values), prioritize exact creator ID (`CR-...`) primary matches ahead of linked SQL records, apply a configurable semantic relevance threshold (`RAG_MIN_SEMANTIC_SCORE`, default `0.25`), and prune uncited unrelated chunks from the final citation list.
5. Format returned rows or aggregations with exact `[SQL: <table>:<primary_key>]` (row-level) or `[SQL: <table>]` (aggregate) citations plus `table_name`, `record_id`, and field-level `fields` evidence for the frontend.

## Context and Generation Rules

The context builder will label each evidence block with its citation before sending it to Gemini:

```text
[EMAIL: EM-0042]
Finance confirmed the payout approval for creator ...
```

The prompt will require Gemini to:

1. Use only the supplied evidence.
2. Cite every factual claim with the provided citation strings.
3. State that evidence is insufficient when the retrieved context does not support an answer.
4. Never fabricate citations, events, people, dates, or amounts.

The API response will include the answer text plus structured source references for the frontend.

## Ingestion Lifecycle

```text
discover source -> extract records -> chunk -> hash -> embed -> store -> index -> validate
```

On a repeat ingestion, a matching `content_hash` is skipped. Each successful embedding batch is persisted immediately, so interrupted indexing can resume without re-embedding completed chunks. Changed or deleted sources update or remove their chunks by `document_id`. Re-indexing does not retrain Gemini.

## Configuration and Secrets

Runtime configuration is loaded from the Git-ignored `.env` file. Secrets must never be placed in source code, tests, documentation, screenshots, issues, or commits.

Required production variables:

```text
GEMINI_API_KEY
GEMINI_MODEL
MONGODB_URI
MONGODB_DB_NAME
```

Optional variables control generation limits, timeout, CORS, retrieval count, and embedding/storage configuration as they are introduced.

After the local model has downloaded once, set `LOCAL_EMBEDDING_LOCAL_FILES_ONLY=true` to prevent the application from contacting the model hub during normal retrieval.

## Hyper-RAG 2.0 Universal Platform Extensions

Hyper-RAG 2.0 expands the original pipeline into a multi-source Universal Data Intelligence & Investigation Platform while preserving the existing stack (FastAPI, MongoDB, Google Gemini, existing embeddings, and vanilla HTML/CSS/JS):

1. **Universal Ingestion (`data_ingestion/`)**: Magic-byte + content detection (`file_detector.py`), dedicated loaders (`pdf_loader.py`, `document_loader.py`, `spreadsheet_loader.py`, `email_loader.py`, `json_loader.py`, `archive_loader.py`), recursive bundle extraction (`extraction_manager.py`), and 8-stage job orchestration (`ingestion_manager.py`) with `content_hash` deduplication and job retry support.
2. **Database Connectivity (`database_engine/`)**: Read-only SQLite adapter (`?mode=ro` + authorizer), static `.sql` dump parser (`sql_dump_parser.py` without arbitrary execution), optional read-only MySQL/PostgreSQL adapters, automatic FK/naming relationship discovery (`relationship_mapper.py`, `schema_inspector.py`), workspace-isolated registry (`database_registry.py`), and hardened `SELECT`-only `query_executor.py` with audit logging.
3. **MongoDB 7-Collection Repository (`backend/mongo_store.py`)**: Manages `sources`, `documents`, `chunks`, `database_schemas`, `structured_records`, `ingestion_jobs`, and `conversations` with tenant isolation (`user_id`, `workspace_id`), optional Atlas `$vectorSearch`, and in-memory fallback when offline.
4. **Intelligent Hybrid Retrieval (`retrieval_engine/`)**: 10-route `query_router.py` classifies queries deterministically (with Gemini fallback when ambiguous) across `vector_retriever.py`, `structured_retriever.py`, and `hybrid_retriever.py`, verified by `evidence_validator.py` and formatted by `citation_manager.py`.
5. **Security & Multi-Tenancy (`backend/main.py`)**: Optional `API_AUTH_TOKEN` Bearer verification, sliding-window rate limiting, `X-User-Id`/`X-Workspace-Id` tenant scoping across all endpoints, XXE blocking on XML, traversal/bomb checks on ZIP archives, and credential redaction on external DB URIs.

## Validation Strategy

1. Unit-test each extractor and chunker with synthetic source files.
2. Test that every chunk retains a valid citation.
3. Test retrieval with known MWI questions and expected source IDs.
4. Test that answers without evidence return an explicit insufficient-evidence response.
5. Test FastAPI upload, chat, history, and document routes.
6. Run the full frontend-to-backend flow before deployment.

## Explicit Non-Goals

- No fine-tuning or model training.
- No answer from the public internet.
- No citation generated without matching stored evidence.
- No LangChain dependency in the initial implementation; direct Python modules keep the citation path inspectable.
