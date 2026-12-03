# Hyper-RAG Project Trace

## Purpose

This is the living implementation record for the project. Every meaningful design decision, module addition, data migration, dependency change, validation result, and deployment change must be recorded here before it is considered complete.

## Project Ownership

| Area | Original responsibility | Current status |
| --- | --- | --- |
| Member 1 | Upload, extraction, preprocessing, chunking | Pending implementation in this repository. |
| Member 2 | Embeddings, vector store, retrieval, context building | Pending implementation in this repository. |
| Member 3 | Gemini generation, FastAPI integration, frontend | Present in the initial repository; integration will be validated and fixed as needed. |

## Implementation Timeline

| Date | Change | Status | Evidence |
| --- | --- | --- | --- |
| 2026-12-02 | Project repository cloned into the local workspace. | Complete | Git remote points to the team repository. |
| 2026-12-02 | Reviewed the MWI dataset README and its citation requirements. | Complete | Dataset requires exact document, SQL, log, email, and Slack citations. |
| 2026-12-02 | Created local Python virtual environment and installed project dependencies. | Complete | `.venv` is present; package setup was run locally. |
| 2026-12-02 | Added local Git-ignored `.env` configuration. | Complete | `.env` is ignored by Git. |
| 2026-12-02 | Added RAG architecture and project trace documentation. | Complete | `docs/RAG_ARCHITECTURE.md` and this file. |
| 2026-12-02 | Cloned and inventoried the MWI dataset at revision `3cfed5e`. | Complete | 44 source files: PDF, DOCX, text, JSON, CSV, logs, and SQLite. |
| 2026-12-02 | Implemented initial citation-preserving extraction and chunking. | Complete | `document_processing/` supports all discovered source formats, including newline-delimited JSON cloud audit logs. |
| 2026-12-02 | Implemented local embedding/index/retrieval pipeline. | Complete | `retrieval_engine/` now has a Gemini embedding adapter, JSON-backed local store, hybrid RRF retrieval, and citation-labelled context builder. |
| 2026-12-02 | Prepared the full MWI dataset without external model calls. | Complete | 52,292 raw source records became 7,811 citation-preserving records and 7,852 searchable chunks after log-block compaction. |
| 2026-12-02 | Made local indexing resumable. | Complete | Completed embedding batches persist to `.rag/index.json`; repeated content hashes are skipped. |
| 2026-12-02 | Corrected local chunk IDs. | Complete | Chunk IDs now include source citation identity, preventing messages or log blocks from overwriting each other in one source file. |
| 2026-12-02 | Rebuilt the full dataset with local embeddings. | Complete | Indexed 16,434 chunks from 16,071 source records using a local 384-dimension model. |
| Pending | Implement embeddings, storage, retrieval, and context builder. | Pending | Retrieval tests. |
| Pending | Integrate modules with existing backend and frontend. | Pending | API and end-to-end tests. |
| Pending | Deploy with managed vector storage. | Pending | Deployment URL and validation report. |

## Architecture Decisions

| ID | Decision | Reason | Status |
| --- | --- | --- | --- |
| ADR-001 | Use RAG instead of model training. | The dataset is evidence-based and requires auditable citations. | Accepted |
| ADR-002 | Use direct Python modules instead of LangChain initially. | The team needs simple, transparent data and citation flow. | Accepted |
| ADR-003 | Use structure-aware recursive chunking. | Native source boundaries protect citation accuracy. | Accepted |
| ADR-004 | Use hybrid retrieval with reciprocal-rank fusion. | Semantic and exact-match search both matter for investigations. | Accepted |
| ADR-005 | Use MongoDB Atlas Vector Search for hosted persistent storage. | It can hold vectors, metadata, documents, and conversations together. | Accepted |
| ADR-006 | Keep secrets only in Git-ignored environment configuration. | Keys and connection strings must never enter version control. | Accepted |
| ADR-007 | Use a local 384-dimension embedding model for development. | Avoids Gemini free-tier indexing limits and keeps the hosted vector footprint small. | Accepted |

## Traceability Rules

### Code Changes

For each code change, record:

- date
- files changed
- purpose
- affected module
- test or manual validation result
- follow-up work or known limitation

### Dataset Changes

For each ingestion run, record:

- dataset revision or commit
- source file counts by type
- extracted record count
- chunk count
- skipped, failed, and duplicate count
- embedding model and vector dimension
- index name or local store path

### Retrieval Changes

For each retrieval change, record:

- retrieval parameters
- validation questions
- expected citations
- returned citations
- accuracy issue and resolution

### Deployment Changes

For each deployment, record:

- deployment environment
- application revision
- secret variable names only, never values
- vector index version
- smoke-test result
- rollback procedure

## Validation Log

| Date | Scope | Command or action | Result | Follow-up |
| --- | --- | --- | --- | --- |
| 2026-12-02 | Repository inspection | Reviewed README, requirements, module layout, and integration adapters. | Existing frontend/backend/generation modules present; processing and retrieval packages absent. | Build Member 1 and Member 2 modules. |
| 2026-12-02 | Test-suite attempt | Ran the existing pytest suite. | Initial health test passed; test run stalled while the configured cloud database was initialized in this environment. | Make database startup and tests independently controllable during integration work. |
| 2026-12-02 | Document-processing tests | Ran `python -m pytest -q tests/test_document_processing.py`. | 4 passed. | Install PDF and DOCX extraction dependencies, then validate the complete dataset extraction. |
| 2026-12-02 | Processing, retrieval, generation, and frontend syntax | Ran targeted pytest files and `node --check frontend/app.js`. | 22 tests passed; JavaScript syntax check passed. | Install PDF and DOCX extraction dependencies, then run full-dataset ingestion. |
| 2026-12-02 | Dataset preflight and final focused validation | Ran the ingestion dry run, targeted tests, compilation, and frontend syntax check. | Preflight completed with 7,852 chunks; 23 focused tests passed. | Run Gemini indexing from the user's VS Code terminal because the agent sandbox blocks outbound socket connections. |
| 2026-12-02 | Gemini indexing attempt | Started local ingestion with the Gemini embedding model. | The free-tier quota returned `429 RESOURCE_EXHAUSTED` after 96 chunk requests; a duplicate-ID defect also meant the partial local index is invalid. | Reset the generated local index and select a quota-sustainable embedding strategy. |
| 2026-12-02 | Chunk-ID regression test | Ran focused processing and generation tests after the ID correction. | 24 tests passed. | Choose local or paid embedding strategy before full ingestion. |
| 2026-12-02 | Local embedding provider | Switched the default embedding provider to `sentence-transformers/all-MiniLM-L6-v2`; added safe index reset support. | 25 focused tests passed. | Download the model and rebuild the local index. |
| 2026-12-02 | Local-model chunk alignment | Reduced chunk and log-block sizes to fit the local model's input window without truncation. | Updated preflight produced 16,071 records and 16,434 chunks; 25 focused tests passed. | Download the model and rebuild the local index. |
| 2026-12-02 | Local retrieval verification | Queried the completed local index without external model calls. | Returned MWI SQL and document citations; 25 focused tests still passed. | Start the FastAPI app and validate a full chat answer through Gemini generation. |
| 2026-12-02 | Exact identifier routing | Added deterministic matching for IDs such as payout, employee, email, and Slack identifiers before semantic retrieval. | Verified `PAY-8239` resolves to `[SQL: payouts:PAY-8239]`; 26 focused tests passed. | Re-test the browser chat after automatic server reload. |

## Current Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Missing processing and retrieval modules | Chat cannot answer from uploaded or MWI data. | Implement modules in the documented order. |
| Lost source metadata during extraction/chunking | Invalid citations and failed evaluation. | Treat citation metadata as required fields in all records/chunks. |
| Empty or irrelevant retrieval | Hallucinated answers. | Require an insufficient-evidence response and test known questions. |
| Hosted database unavailable | API delays or failed persistence. | Use explicit connection timeouts, health reporting, and a safe fallback for local development. |
| Free Gemini embedding quota | Full indexing may stop with `429 RESOURCE_EXHAUSTED`. | Use a local embedding model for development or enable a paid API tier before production-scale ingestion. |
| Accidental secret exposure | Unauthorized API/database access. | Keep `.env` ignored and rotate exposed credentials immediately. |

## Update Checklist

Before marking any implementation step complete:

1. Update `docs/RAG_ARCHITECTURE.md` if the design changed.
2. Add a dated entry to the implementation timeline above.
3. Add a validation-log entry with the actual result.
4. Record new dependencies in `requirements.txt` and their purpose.
5. Confirm no secret values appear in Git status, documentation, tests, or commits.
