"""Frontend structure, serving, responsiveness, and JS behavior checks."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def test_frontend_static_routes_served(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL"):
        monkeypatch.delenv(var, raising=False)
    app = create_app()
    client = TestClient(app)

    for route in ("/app", "/ui"):
        res = client.get(route)
        assert res.status_code == 200
        assert "What would you like to explore?" in res.text

    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200
    assert "--bg-page" in css_res.text

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    assert "/api/chat" in js_res.text


def test_html_minimalist_structure_and_accessibility() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")

    # Required three-part layout & UX elements
    required_snippets = [
        "Hyper-RAG",
        'id="new-chat-btn"',
        'id="history-search-input"',
        'id="conversation-list"',
        'id="document-list"',
        "What would you like to explore?",
        'class="suggestion-card"',
        'id="messages-container"',
        'id="chat-input"',
        'id="send-btn"',
        'id="attach-btn"',
        'id="file-input"',
        'id="attachment-list"',
        'id="drop-overlay"',
        'id="error-banner"',
        'id="sidebar-toggle-btn"',
        'id="theme-toggle-btn"',
        'id="theme-menu"',
        'data-theme-choice="default"',
        'data-theme-choice="github"',
        'data-theme-choice="dark_noir"',
        'data-theme-choice="nothing"',
        "Doto",
    ]
    for snippet in required_snippets:
        assert snippet in html, f"Missing expected HTML element: {snippet}"

    # No frontend frameworks (React, Vue, Angular)
    lowered = html.lower()
    for forbidden in ("react", "vue", "angular"):
        assert forbidden not in lowered, f"Unexpected framework reference: {forbidden}"


def test_css_responsive_layout_and_minimalist_design() -> None:
    css = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")

    assert "@media (max-width: 860px)" in css
    assert ".sidebar.open" in css
    assert ".drop-overlay" in css
    assert ".attachment-progress-bar" in css
    assert ".code-block" in css
    assert ".sources-list" in css
    assert "--font-nothing" in css
    assert '[data-theme="github"]' in css
    assert '[data-theme="dark_noir"]' in css
    assert '[data-theme="nothing"]' in css
    assert ".theme-toggle-btn" in css
    assert ".theme-menu" in css
    assert "linear-gradient" not in css.lower()
    assert "radial-gradient" not in css.lower()


def test_js_handlers_present_for_upload_chat_history_and_errors() -> None:
    js = (FRONTEND_DIR / "app.js").read_text(encoding="utf-8")

    for expected in (
        "/api/upload",
        "/api/chat",
        "/api/history",
        "/api/documents",
        "dragenter",
        "dragover",
        "dragleave",
        "drop",
        "XMLHttpRequest",
        "shiftKey",
        "navigator.clipboard.writeText",
        "showError",
        "data-theme",
        "hyper-rag-theme",
        "themeToggleBtn",
        "themeMenu",
    ):
        assert expected in js, f"Missing expected frontend behavior: {expected}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_frontend_js_syntax_and_helper_behavior() -> None:
    app_js_path = FRONTEND_DIR / "app.js"

    syntax_check = subprocess.run(
        ["node", "--check", str(app_js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_check.returncode == 0, syntax_check.stderr

    node_script = r"""
const assert = require('assert');
const helpers = require(process.argv[1]);

// File size formatting & extension parsing
assert.strictEqual(helpers.formatFileSize(512), '512 B');
assert.strictEqual(helpers.formatFileSize(1536), '1.5 KB');
assert.strictEqual(helpers.getFileExtension('Research_Paper.PDF'), '.pdf');
assert.strictEqual(helpers.getFileExtension('README'), '');

// Conversation title derivation & filtering
const longTitle = helpers.deriveConversationTitle('   Explain   how   retrieval   works   in   Hyper-RAG   for   multiple   documents   ');
assert.ok(longTitle.length <= 48 && longTitle.endsWith('...'));

const convs = [
  { id: '1', title: 'Quarterly report', messages: [{ role: 'user', content: 'Revenue?' }] },
  { id: '2', title: 'Architecture notes', messages: [{ role: 'assistant', content: 'FastAPI backend' }] },
];
assert.strictEqual(helpers.filterConversations(convs, 'fastapi').length, 1);
assert.strictEqual(helpers.filterConversations(convs, 'quarterly')[0].id, '1');

// Markdown rendering + XSS escaping
const md = [
  '# Summary',
  'Key **finding** with `inline_code` and <script>alert(1)</script>.',
  '',
  '- Item one',
  '- Item two',
  '',
  '```python',
  'print("hello")',
  '```'
].join('\n');

const html = helpers.renderMarkdown(md);
assert.ok(html.includes('<h1>Summary</h1>'));
assert.ok(html.includes('<strong>finding</strong>'));
assert.ok(html.includes('<code>inline_code</code>'));
assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
assert.ok(!html.includes('<script>'));
assert.ok(html.includes('<ul>') && html.includes('<li>Item one</li>'));
assert.ok(html.includes('class="code-block"') && html.includes('print(&quot;hello&quot;)'));

assert.deepStrictEqual(helpers.VALID_THEMES, ['default', 'github', 'dark_noir', 'nothing']);
assert.strictEqual(helpers.resolveTheme('github'), 'github');
assert.strictEqual(helpers.resolveTheme('DARK_NOIR'), 'dark_noir');
assert.strictEqual(helpers.resolveTheme('nothing'), 'nothing');
assert.strictEqual(helpers.resolveTheme('unknown-theme'), 'default');

// Source citation formatting & deduplication
const parsedDoc = helpers.parseSourceCitation({ citation: '[DOC: Cloud_Configuration_Standard.pdf#p2]' });
assert.strictEqual(parsedDoc.category, 'Document');
assert.strictEqual(parsedDoc.reference, 'Cloud_Configuration_Standard.pdf (#p2)');

const parsedLog = helpers.parseSourceCitation({ citation: '[LOG: cloud_acl_audit.json:7108]' });
assert.strictEqual(parsedLog.category, 'Audit Log');
assert.strictEqual(parsedLog.reference, 'cloud_acl_audit.json (line 7108)');

const parsedEmail = helpers.parseSourceCitation({ citation: '[EMAIL: EM-0103]' });
assert.strictEqual(parsedEmail.category, 'Email');
assert.strictEqual(parsedEmail.reference, 'EM-0103');

const grouped = helpers.groupAndFormatSources([
  { index: 1, citation: '[DOC: README.md#section:root]', excerpt: 'Overview text' },
  { index: 2, citation: '[SLACK: SL-0318]', excerpt: 'Bucket message' },
  { index: 3, citation: '[DOC: README.md#section:root]', excerpt: 'Overview text' },
]);
assert.strictEqual(grouped.length, 2);
assert.deepStrictEqual(grouped[0].indices, [1, 3]);
assert.strictEqual(grouped[1].category, 'Slack');
assert.strictEqual(grouped[1].reference, 'SL-0318');

console.log(JSON.stringify({ ok: true }));
"""
    run_res = subprocess.run(
        ["node", "-e", node_script, str(app_js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, run_res.stderr
    assert json.loads(run_res.stdout.strip()) == {"ok": True}
