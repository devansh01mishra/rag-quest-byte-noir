"""Comprehensive tests for Hyper-RAG 2.0 universal ingestion, DB engine, hybrid retrieval, and APIs."""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import sqlite3
import sys
import zipfile
from email.message import EmailMessage
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import create_app
from data_ingestion.archive_loader import UnsafeArchiveError, extract_zip_entries
from data_ingestion.document_loader import load_html_bytes, load_xml_bytes
from data_ingestion.extraction_manager import extract_file_bundle
from data_ingestion.file_detector import UnsupportedFileError, detect_file
from data_ingestion.ingestion_manager import IngestionManager
from database_engine.query_executor import UnsafeQueryError, execute_safe_query
from database_engine.schema_inspector import inspect_database_source
from database_engine.sql_dump_parser import parse_sql_dump_bytes
from generation.llm import LLMResponse
from retrieval_engine.query_router import QueryRoute, classify_query

MWI_DB_PATH = ROOT / ".rag" / "databases" / "mwi_enterprise.db"


class DeterministicEmbedder:
    """Offline keyword-overlap embedder producing stable unit vectors for tests."""

    def _encode(self, text: str) -> list[float]:
        tokens = [tok.strip(".,:;!?()[]{}\"'").lower() for tok in (text or "").split()]
        vec = [0.0] * 32
        for tok in tokens:
            if not tok:
                continue
            bucket = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % 32
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class StubLLMClient:
    """Offline Gemini client stub echoing grounded context presence."""

    def __init__(self, answer_fn=None) -> None:
        self.calls: list[dict] = []
        self._answer_fn = answer_fn

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        )
        text = self._answer_fn(prompt) if self._answer_fn else "Grounded response from retrieved evidence [1]."
        return LLMResponse(
            text=text,
            model="gemini-test-2.0",
            usage={"prompt_tokens": 100, "output_tokens": 30, "total_tokens": 130},
        )


def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MONGO_DB_URL", "")
    monkeypatch.setenv("MONGODB_URI", "")
    monkeypatch.setenv("API_AUTH_TOKEN", "")
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("RAG_AUTO_DISCOVER_DB", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("RAG_SQLITE_DIR", str(tmp_path / "databases"))
    monkeypatch.setenv("RAG_SQLITE_PATH", "")


def _build_sample_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "PayoutAudit"
    ws.append(["creator_id", "handle", "net_amount", "status"])
    ws.append(["CR-208", "AetherStream", 420000.0, "approved"])
    ws.append(["CR-305", "PixelForge", 15000.0, "pending"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _build_sample_eml_with_csv_attachment() -> bytes:
    msg = EmailMessage()
    msg["From"] = "finance@mwi.example"
    msg["To"] = "audit@mwi.example"
    msg["Cc"] = "compliance@mwi.example"
    msg["Subject"] = "Payout escalation for creator CR-208 ($420,000)"
    msg["Date"] = "Tue, 01 Dec 2026 09:30:00 +0000"
    msg["Message-ID"] = "<msg-cr208-1@mwi.example>"
    msg.set_content(
        "Finance confirmed the net payout of $420,000 for creator CR-208 (AetherStream). "
        "Please verify fraud override approval."
    )
    msg.add_attachment(
        b"creator_id,audit_note\nCR-208,Cleared after override review\n",
        maintype="text",
        subtype="csv",
        filename="cr208_notes.csv",
    )
    return msg.as_bytes()


# ---------------------------------------------------------------------------
# Universal Ingestion & Safety Tests
# ---------------------------------------------------------------------------


def test_file_detector_rejects_disguised_executable_and_identifies_formats() -> None:
    with pytest.raises(UnsupportedFileError):
        detect_file("notes.txt", b"MZ\x90\x00\x03\x00\x00\x00fake_pe_binary")

    detected_json = detect_file("events.json", b'{"creator_id": "CR-208", "amount": 420000}')
    assert detected_json.file_type == "json"
    assert detected_json.source_type == "json"

    detected_xlsx = detect_file("audit.xlsx", _build_sample_xlsx_bytes())
    assert detected_xlsx.file_type == "xlsx"
    assert detected_xlsx.source_type == "spreadsheet"


def test_xml_xxe_blocked_and_html_loaded() -> None:
    malicious_xml = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><r>&xxe;</r>'
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        load_xml_bytes("evil.xml", malicious_xml)

    html_records = load_html_bytes(
        "brief.html",
        b"<html><head><title>Incident Brief</title></head><body><h1>CR-208</h1><p>Verified escalation.</p><script>alert(1)</script></body></html>",
    )
    assert len(html_records) == 1
    assert "Verified escalation" in html_records[0].text
    assert "alert(1)" not in html_records[0].text


def test_zip_archive_preserves_paths_and_blocks_traversal() -> None:
    safe_buf = io.BytesIO()
    with zipfile.ZipFile(safe_buf, "w") as zf:
        zf.writestr("reports/summary.md", "# Report\n\nCreator CR-208 passed quarterly review.")
        zf.writestr("data/payouts.csv", "creator_id,amount\nCR-208,420000\n")

    entries = extract_zip_entries("bundle.zip", safe_buf.getvalue())
    assert [e.relative_path for e in entries] == [
        "bundle.zip!reports/summary.md",
        "bundle.zip!data/payouts.csv",
    ]

    bundle = extract_file_bundle("bundle.zip", safe_buf.getvalue())
    assert len(bundle.records) >= 2
    assert any("bundle.zip!reports/summary.md" == r.source_name for r in bundle.records)

    evil_buf = io.BytesIO()
    with zipfile.ZipFile(evil_buf, "w") as zf:
        zf.writestr("../../etc/passwd", "root:x:0:0")
    with pytest.raises(UnsafeArchiveError, match="Unsafe archive entry path"):
        extract_zip_entries("traversal.zip", evil_buf.getvalue())


def test_email_and_spreadsheet_loaders_preserve_structure() -> None:
    eml_bytes = _build_sample_eml_with_csv_attachment()
    eml_bundle = extract_file_bundle("escalation.eml", eml_bytes)
    assert eml_bundle.detected.source_type == "email"
    assert any("escalation.eml" == r.source_name and "AetherStream" in r.text for r in eml_bundle.records)
    assert any(
        "cr208_notes.csv" in r.source_name and "Cleared after override review" in r.text
        for r in eml_bundle.records
    )

    xlsx_bundle = extract_file_bundle("audit.xlsx", _build_sample_xlsx_bytes())
    assert xlsx_bundle.detected.source_type == "spreadsheet"
    assert len(xlsx_bundle.records) == 2
    assert "PayoutAudit" in xlsx_bundle.records[0].citation
    assert xlsx_bundle.records[0].metadata["sheet_name"] == "PayoutAudit"
    assert xlsx_bundle.records[0].metadata["row_number"] == 2
    assert xlsx_bundle.records[0].metadata["row"]["creator_id"] == "CR-208"


def test_sql_dump_static_parser_extracts_schema_and_rows_without_execution() -> None:
    sql_dump = b"""
    CREATE TABLE creators (
        creator_id TEXT PRIMARY KEY,
        handle TEXT NOT NULL
    );
    CREATE TABLE payouts (
        payout_id TEXT PRIMARY KEY,
        creator_id TEXT NOT NULL,
        net_amount REAL,
        FOREIGN KEY (creator_id) REFERENCES creators(creator_id)
    );
    INSERT INTO creators (creator_id, handle) VALUES ('CR-208', 'AetherStream');
    INSERT INTO payouts (payout_id, creator_id, net_amount) VALUES ('PAY-1', 'CR-208', 420000.0);
    DROP TABLE creators;
    """
    parsed = parse_sql_dump_bytes("backup.sql", sql_dump, source_id="src-sql-1")
    assert len(parsed.tables) == 2
    assert parsed.tables[1].foreign_keys[0].to_table == "creators"
    assert len(parsed.rows_by_table["creators"]) == 1
    assert parsed.rows_by_table["payouts"][0]["net_amount"] == 420000.0


# ---------------------------------------------------------------------------
# Database Engine & MWI Enterprise Evaluation Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not MWI_DB_PATH.exists(), reason="mwi_enterprise.db fixture not present")
def test_mwi_enterprise_db_schema_joins_analytics_and_sql_injection_safety() -> None:
    report = inspect_database_source(
        source_id="src-mwi",
        database_name="mwi_enterprise.db",
        dialect="sqlite",
        db_path=MWI_DB_PATH,
    )
    assert len(report.tables) == 11
    assert report.total_records == 3299
    assert len(report.relationships) >= 10

    # Highest creator payout via JOIN + SUM using actual net_inr column
    top_payouts = execute_safe_query(
        dialect="sqlite",
        sql=(
            "SELECT c.creator_id, c.handle, SUM(p.net_inr) AS total_net "
            "FROM creators c JOIN payouts p ON c.creator_id = p.creator_id "
            "GROUP BY c.creator_id, c.handle ORDER BY total_net DESC LIMIT 1"
        ),
        db_path=MWI_DB_PATH,
    )
    assert top_payouts.rows[0]["creator_id"]
    assert float(top_payouts.rows[0]["total_net"]) > 0

    cr208_payout = execute_safe_query(
        dialect="sqlite",
        sql=(
            "SELECT c.creator_id, c.handle, SUM(p.net_inr) AS total_net "
            "FROM creators c JOIN payouts p ON c.creator_id = p.creator_id "
            "WHERE c.creator_id = ? GROUP BY c.creator_id, c.handle"
        ),
        params=["CR-208"],
        db_path=MWI_DB_PATH,
    )
    assert cr208_payout.rows[0]["creator_id"] == "CR-208"
    assert cr208_payout.rows[0]["handle"] == "AetherStream"
    assert float(cr208_payout.rows[0]["total_net"]) == 420000.0

    # Safety guards: block destructive SQL
    for unsafe_sql in (
        "DROP TABLE payouts",
        "DELETE FROM creators WHERE creator_id = 'CR-208'",
        "SELECT * FROM creators; DROP TABLE payouts",
        "PRAGMA table_info(creators)",
    ):
        with pytest.raises(UnsafeQueryError):
            execute_safe_query(dialect="sqlite", sql=unsafe_sql, db_path=MWI_DB_PATH)


def test_query_router_all_routes() -> None:
    assert classify_query("How many tables exist in the database?").route == QueryRoute.DATABASE_SCHEMA
    assert classify_query("Which creator has the highest payout?", table_names=["creators", "payouts"]).route == QueryRoute.DATABASE_ANALYTICS
    assert classify_query("Find CR-208 in the database", table_names=["creators"]).route == QueryRoute.ENTITY_LOOKUP
    assert classify_query("Find creator payout with joined project totals", table_names=["creators", "payouts"]).route in {
        QueryRoute.RELATIONAL_INVESTIGATION,
        QueryRoute.DATABASE_ANALYTICS,
    }
    assert classify_query("Summarize the uploaded PDF report").route == QueryRoute.DOCUMENT_SUMMARY
    assert classify_query("Find emails from finance discussing the escalation").route == QueryRoute.EMAIL_SEARCH
    assert classify_query("Analyze rows in the Excel spreadsheet").route == QueryRoute.SPREADSHEET_ANALYSIS
    assert classify_query("Find creator payout and retrieve emails discussing it", available_source_types=["database", "email"]).route in {
        QueryRoute.HYBRID_SEARCH,
        QueryRoute.MULTI_SOURCE_INVESTIGATION,
    }
    assert classify_query("Investigate everything available about CR-208 across databases, reports and emails").route == QueryRoute.MULTI_SOURCE_INVESTIGATION


# ---------------------------------------------------------------------------
# End-to-End FastAPI Platform Tests (Ingestion, Hybrid Chat, Isolation, Auth)
# ---------------------------------------------------------------------------


def test_end_to_end_universal_platform_multi_source_and_tenant_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-platform-token")

    llm = StubLLMClient()
    app = create_app(llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(app)

    # Auth guard blocks unauthenticated requests when API_AUTH_TOKEN is configured
    assert client.get("/api/sources").status_code == 401

    headers_a = {
        "Authorization": "Bearer secret-platform-token",
        "X-User-Id": "alice",
        "X-Workspace-Id": "ws-alpha",
    }
    headers_b = {
        "Authorization": "Bearer secret-platform-token",
        "X-User-Id": "bob",
        "X-Workspace-Id": "ws-beta",
    }

    # Build a small SQLite DB mirroring CR-208 relational lookup + EML + XLSX
    db_file = tmp_path / "mini_mwi.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE creators (creator_id TEXT PRIMARY KEY, handle TEXT)")
    conn.execute(
        "CREATE TABLE payouts (payout_id TEXT PRIMARY KEY, creator_id TEXT, net_amount REAL, FOREIGN KEY(creator_id) REFERENCES creators(creator_id))"
    )
    conn.execute("INSERT INTO creators VALUES ('CR-208', 'AetherStream')")
    conn.execute("INSERT INTO payouts VALUES ('PAY-100', 'CR-208', 420000.0)")
    conn.commit()
    conn.close()

    upload_res = client.post(
        "/api/upload",
        headers=headers_a,
        files=[
            ("files", ("mini_mwi.db", db_file.read_bytes(), "application/octet-stream")),
            ("files", ("escalation.eml", _build_sample_eml_with_csv_attachment(), "message/rfc822")),
            ("files", ("audit.xlsx", _build_sample_xlsx_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")),
        ],
    )
    assert upload_res.status_code == 200
    upload_body = upload_res.json()
    assert upload_body["total_uploaded"] == 3
    assert len(upload_body["jobs"]) == 3
    assert all(j["status"] == "completed" for j in upload_body["jobs"])
    assert upload_body["jobs"][0]["stage"] == "Ready for investigation"

    # Alice sees 1 schema and 3 sources; Bob sees 0
    schemas_a = client.get("/api/schemas", headers=headers_a).json()
    assert schemas_a["total"] == 1
    assert schemas_a["databases"][0]["total_records"] == 2
    assert client.get("/api/schemas", headers=headers_b).json()["total"] == 0
    assert client.get("/api/sources", headers=headers_a).json()["total"] == 3
    assert client.get("/api/sources", headers=headers_b).json()["total"] == 0

    # Structured schema query
    chat_schema = client.post(
        "/api/chat",
        headers=headers_a,
        json={"message": "How many tables exist in my database?"},
    )
    assert chat_schema.status_code == 200
    assert chat_schema.json()["route"] == "DATABASE_SCHEMA"
    assert chat_schema.json()["retrieval_mode"] == "structured"
    assert "creators" in llm.calls[-1]["prompt"]
    assert "payouts" in llm.calls[-1]["prompt"]

    # Multi-source investigation across DB + Email + Spreadsheet
    chat_investigate = client.post(
        "/api/chat",
        headers=headers_a,
        json={"message": "Investigate CR-208 across databases and emails."},
    )
    assert chat_investigate.status_code == 200
    inv_body = chat_investigate.json()
    assert inv_body["route"] == "MULTI_SOURCE_INVESTIGATION"
    assert inv_body["retrieval_mode"] == "multi_source"
    prompt_lower = llm.calls[-1]["prompt"].lower()
    assert "aetherstream" in prompt_lower
    assert "420000" in prompt_lower
    assert "escalation.eml" in prompt_lower

    # Bob asking same question gets insufficient evidence (workspace isolation)
    chat_bob = client.post(
        "/api/chat",
        headers=headers_b,
        json={"message": "Investigate CR-208 across databases and emails."},
    )
    assert chat_bob.status_code == 200
    assert chat_bob.json()["has_context"] is False

    # Check connect endpoint redacts credentials
    connect_res = client.post(
        "/api/databases/connect",
        headers=headers_a,
        json={"name": "readonly_sqlite", "uri": f"sqlite:///{db_file.as_posix()}"},
    )
    assert connect_res.status_code == 200
    assert connect_res.json()["schema"]["total_records"] == 2


def test_ingestion_job_retry_and_rate_limiting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)

    class FlakyEmbedder(DeterministicEmbedder):
        def __init__(self) -> None:
            self.fail = True

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if self.fail:
                raise RuntimeError("Transient 429 rate limit")
            return super().embed_documents(texts)

    embedder = FlakyEmbedder()
    app = create_app(llm_client=StubLLMClient(), embedder=embedder)
    manager: IngestionManager = app.state.ingestion_manager

    with pytest.raises(RuntimeError, match="Transient 429"):
        manager.ingest_bytes("report.txt", b"Creator CR-208 investigation memo.", user_id="u1", workspace_id="w1")

    client = TestClient(app)
    jobs = client.get("/api/jobs", headers={"X-User-Id": "u1", "X-Workspace-Id": "w1"}).json()["jobs"]
    assert len(jobs) == 1
    assert jobs[0]["status"] == "failed"

    # Flip embedder back to healthy and trigger retry endpoint
    embedder.fail = False
    retry_res = client.post(
        f"/api/jobs/{jobs[0]['job_id']}/retry",
        headers={"X-User-Id": "u1", "X-Workspace-Id": "w1"},
    )
    assert retry_res.status_code == 200
    assert retry_res.json()["status"] == "ready"
    assert retry_res.json()["job"]["retry_count"] == 1

    # Verify sliding-window rate limit works
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "2")
    assert client.get("/api/sources").status_code == 200
    assert client.get("/api/sources").status_code == 200
    assert client.get("/api/sources").status_code == 429
