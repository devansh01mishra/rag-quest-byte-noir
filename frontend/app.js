(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // Pure Helpers (also exported for Node-based tests when module is defined)
  // ---------------------------------------------------------------------------

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatFileSize(bytes) {
    if (typeof bytes !== "number" || Number.isNaN(bytes) || bytes < 0) {
      return "0 B";
    }
    if (bytes < 1024) return `${bytes} B`;
    const units = ["KB", "MB", "GB"];
    let value = bytes / 1024;
    let unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
      value /= 1024;
      unitIndex += 1;
    }
    return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[unitIndex]}`;
  }

  function getFileExtension(filename) {
    if (!filename || typeof filename !== "string") return "";
    const idx = filename.lastIndexOf(".");
    if (idx <= 0 || idx === filename.length - 1) return "";
    return filename.slice(idx).toLowerCase();
  }

  function deriveConversationTitle(firstMessage, maxLength = 48) {
    const cleaned = String(firstMessage || "").replace(/\s+/g, " ").trim();
    if (!cleaned) return "New conversation";
    if (cleaned.length <= maxLength) return cleaned;
    return `${cleaned.slice(0, maxLength - 3).trimEnd()}...`;
  }

  function filterConversations(conversations, query) {
    const q = String(query || "").trim().toLowerCase();
    if (!q) return conversations;
    return conversations.filter((conv) => {
      const titleMatch = String(conv.title || "").toLowerCase().includes(q);
      if (titleMatch) return true;
      if (Array.isArray(conv.messages)) {
        return conv.messages.some((m) =>
          String(m.content || "").toLowerCase().includes(q)
        );
      }
      return false;
    });
  }

  function formatInlineMarkdown(escapedText) {
    let out = escapedText;
    // Inline code
    out = out.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    // Bold
    out = out.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    // Italic
    out = out.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    // Safe http/https links
    out = out.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    return out;
  }

  function renderMarkdown(markdown) {
    const source = String(markdown || "").replace(/\r\n/g, "\n");
    if (!source.trim()) return "";

    // Extract fenced code blocks before inline parsing
    const codeBlocks = [];
    const withPlaceholders = source.replace(
      /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g,
      (_, lang, code) => {
        const index = codeBlocks.length;
        const safeLang = escapeHtml(lang || "text");
        const safeCode = escapeHtml(code.replace(/\n$/, ""));
        codeBlocks.push(
          `<div class="code-block">` +
            `<div class="code-block-header"><span>${safeLang}</span>` +
            `<button type="button" class="copy-btn code-copy-btn" data-code-index="${index}">Copy</button></div>` +
            `<pre><code>${safeCode}</code></pre>` +
          `</div>`
        );
        return `\n@@CODE_BLOCK_${index}@@\n`;
      }
    );

    const lines = withPlaceholders.split("\n");
    const htmlParts = [];
    let listType = null;
    let paragraphLines = [];

    function flushParagraph() {
      if (paragraphLines.length > 0) {
        const joined = paragraphLines.map((l) => formatInlineMarkdown(escapeHtml(l))).join("<br>");
        htmlParts.push(`<p>${joined}</p>`);
        paragraphLines = [];
      }
    }

    function closeList() {
      if (listType) {
        htmlParts.push(listType === "ol" ? "</ol>" : "</ul>");
        listType = null;
      }
    }

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();

      const blockMatch = trimmed.match(/^@@CODE_BLOCK_(\d+)@@$/);
      if (blockMatch) {
        flushParagraph();
        closeList();
        htmlParts.push(codeBlocks[Number(blockMatch[1])]);
        continue;
      }

      if (!trimmed) {
        flushParagraph();
        closeList();
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        flushParagraph();
        closeList();
        const level = headingMatch[1].length;
        htmlParts.push(
          `<h${level}>${formatInlineMarkdown(escapeHtml(headingMatch[2]))}</h${level}>`
        );
        continue;
      }

      const quoteMatch = trimmed.match(/^>\s?(.*)$/);
      if (quoteMatch) {
        flushParagraph();
        closeList();
        htmlParts.push(
          `<blockquote>${formatInlineMarkdown(escapeHtml(quoteMatch[1]))}</blockquote>`
        );
        continue;
      }

      const ulMatch = trimmed.match(/^[-*+]\s+(.+)$/);
      if (ulMatch) {
        flushParagraph();
        if (listType !== "ul") {
          closeList();
          htmlParts.push("<ul>");
          listType = "ul";
        }
        htmlParts.push(`<li>${formatInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        flushParagraph();
        if (listType !== "ol") {
          closeList();
          htmlParts.push("<ol>");
          listType = "ol";
        }
        htmlParts.push(`<li>${formatInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
        continue;
      }

      closeList();
      paragraphLines.push(rawLine);
    }

    flushParagraph();
    closeList();
    return htmlParts.join("\n");
  }

  const VALID_THEMES = ["default", "github-black", "neural-noir", "classic-paper"];
  const THEME_STORAGE_KEY = "hyper-rag-theme";

  function normalizeTheme(theme) {
    return VALID_THEMES.includes(theme) ? theme : "default";
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      escapeHtml,
      formatFileSize,
      getFileExtension,
      deriveConversationTitle,
      filterConversations,
      renderMarkdown,
      normalizeTheme,
      VALID_THEMES,
    };
  }

  if (typeof document === "undefined") {
    return;
  }

  // ---------------------------------------------------------------------------
  // Application State & DOM References
  // ---------------------------------------------------------------------------

  const state = {
    conversations: [],
    activeConversationId: null,
    draftMessages: [],
    documents: [],
    schemas: [],
    attachments: [],
    supportedFormats: null,
    searchQuery: "",
    isGenerating: false,
    dragDepth: 0,
  };

  const els = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    sidebarToggleBtn: document.getElementById("sidebar-toggle-btn"),
    sidebarCloseBtn: document.getElementById("sidebar-close-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    historySearchInput: document.getElementById("history-search-input"),
    conversationList: document.getElementById("conversation-list"),
    conversationsEmpty: document.getElementById("conversations-empty"),
    documentList: document.getElementById("document-list"),
    documentsEmpty: document.getElementById("documents-empty"),
    documentsCount: document.getElementById("documents-count"),
    schemaList: document.getElementById("schema-list"),
    schemasEmpty: document.getElementById("schemas-empty"),
    schemasCount: document.getElementById("schemas-count"),
    schemaModal: document.getElementById("schema-modal"),
    schemaModalBackdrop: document.getElementById("schema-modal-backdrop"),
    schemaModalClose: document.getElementById("schema-modal-close"),
    schemaModalTitle: document.getElementById("schema-modal-title"),
    schemaModalSubtitle: document.getElementById("schema-modal-subtitle"),
    schemaModalBody: document.getElementById("schema-modal-body"),
    mainArea: document.getElementById("main-area"),
    activeChatTitle: document.getElementById("active-chat-title"),
    statusIndicator: document.getElementById("status-indicator"),
    statusText: document.getElementById("status-text"),
    themeSelect: document.getElementById("theme-select"),
    dropOverlay: document.getElementById("drop-overlay"),
    dropOverlayFormats: document.getElementById("drop-overlay-formats"),
    chatViewport: document.getElementById("chat-viewport"),
    welcomeScreen: document.getElementById("welcome-screen"),
    messagesContainer: document.getElementById("messages-container"),
    errorBanner: document.getElementById("error-banner"),
    errorBannerText: document.getElementById("error-banner-text"),
    errorBannerClose: document.getElementById("error-banner-close"),
    chatForm: document.getElementById("chat-form"),
    attachmentList: document.getElementById("attachment-list"),
    fileInput: document.getElementById("file-input"),
    attachBtn: document.getElementById("attach-btn"),
    chatInput: document.getElementById("chat-input"),
    sendBtn: document.getElementById("send-btn"),
  };

  // ---------------------------------------------------------------------------
  // API Helpers
  // ---------------------------------------------------------------------------

  async function apiRequest(path, options = {}) {
    const response = await fetch(path, options);
    let data = null;
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      data = await response.json();
    } else {
      const text = await response.text();
      data = text ? { detail: text } : null;
    }

    if (!response.ok) {
      const detail =
        (data && (data.detail || data.message || data.error)) ||
        `Request failed (${response.status})`;
      throw new Error(detail);
    }
    return data;
  }

  function showError(message) {
    els.errorBannerText.textContent = message;
    els.errorBanner.hidden = false;
  }

  function clearError() {
    els.errorBanner.hidden = true;
    els.errorBannerText.textContent = "";
  }

  // ---------------------------------------------------------------------------
  // Sidebar & Mobile Drawer
  // ---------------------------------------------------------------------------

  function isMobileViewport() {
    return window.matchMedia("(max-width: 860px)").matches;
  }

  function setMobileSidebarOpen(open) {
    if (open) {
      els.sidebar.classList.add("open");
      els.sidebarBackdrop.hidden = false;
      els.sidebarToggleBtn.setAttribute("aria-expanded", "true");
    } else {
      els.sidebar.classList.remove("open");
      els.sidebarBackdrop.hidden = true;
      els.sidebarToggleBtn.setAttribute("aria-expanded", "false");
    }
  }

  function toggleSidebar() {
    if (isMobileViewport()) {
      const isOpen = els.sidebar.classList.contains("open");
      setMobileSidebarOpen(!isOpen);
    } else {
      const collapsed = els.sidebar.classList.toggle("collapsed");
      els.sidebarToggleBtn.setAttribute("aria-expanded", String(!collapsed));
    }
  }

  // ---------------------------------------------------------------------------
  // Rendering
  // ---------------------------------------------------------------------------

  function getActiveConversation() {
    if (!state.activeConversationId) return null;
    return (
      state.conversations.find((c) => c.id === state.activeConversationId) || null
    );
  }

  function renderConversations() {
    const filtered = filterConversations(state.conversations, state.searchQuery);
    els.conversationList.innerHTML = "";
    els.conversationsEmpty.hidden = filtered.length > 0;
    if (filtered.length === 0) {
      els.conversationsEmpty.textContent = state.searchQuery
        ? "No matching conversations."
        : "No conversations yet.";
    }

    for (const conv of filtered) {
      const li = document.createElement("li");
      li.className = "sidebar-item";
      if (conv.id === state.activeConversationId) {
        li.classList.add("active");
      }

      const selectBtn = document.createElement("button");
      selectBtn.type = "button";
      selectBtn.className = "sidebar-item-btn";
      selectBtn.title = conv.title || "Untitled conversation";
      selectBtn.innerHTML =
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />' +
        "</svg>" +
        `<span class="sidebar-item-title">${escapeHtml(conv.title || "Untitled conversation")}</span>`;
      selectBtn.addEventListener("click", () => selectConversation(conv.id));

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "item-delete-btn";
      deleteBtn.setAttribute("aria-label", `Delete conversation ${conv.title || ""}`);
      deleteBtn.title = "Delete conversation";
      deleteBtn.innerHTML =
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M3 6h18M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2" />' +
        "</svg>";
      deleteBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteConversation(conv.id);
      });

      li.appendChild(selectBtn);
      li.appendChild(deleteBtn);
      els.conversationList.appendChild(li);
    }
  }

  function renderDocuments() {
    els.documentList.innerHTML = "";
    els.documentsCount.textContent = String(state.documents.length);
    els.documentsEmpty.hidden = state.documents.length > 0;

    for (const doc of state.documents) {
      const li = document.createElement("li");
      li.className = "doc-item";

      const meta = document.createElement("div");
      meta.className = "doc-meta";

      const ext = (doc.file_type || getFileExtension(doc.name) || "FILE")
        .replace(/^\./, "")
        .toUpperCase();

      const tag = document.createElement("span");
      tag.className = "doc-type-tag";
      tag.textContent = ext;

      const name = document.createElement("span");
      name.className = "doc-name";
      name.textContent = doc.name || doc.id;
      name.title = doc.name || doc.id;

      meta.appendChild(tag);
      meta.appendChild(name);
      li.appendChild(meta);

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "item-delete-btn";
      deleteBtn.setAttribute("aria-label", `Delete document ${doc.name || doc.id}`);
      deleteBtn.title = "Delete document";
      deleteBtn.innerHTML =
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M18 6 6 18M6 6l12 12" />' +
        "</svg>";
      deleteBtn.addEventListener("click", () => deleteDocument(doc.id));

      li.appendChild(deleteBtn);
      els.documentList.appendChild(li);
    }
  }

  function renderSchemas() {
    if (!els.schemaList || !els.schemasEmpty || !els.schemasCount) return;
    els.schemaList.innerHTML = "";
    els.schemasCount.textContent = String(state.schemas.length);
    els.schemasEmpty.hidden = state.schemas.length > 0;

    for (const db of state.schemas) {
      const li = document.createElement("li");
      li.className = "sidebar-item";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sidebar-item-btn";
      btn.title = `Inspect schema for ${db.database_name}`;

      const badge = document.createElement("span");
      badge.className = "doc-ext-badge";
      badge.textContent = (db.dialect || "DB").slice(0, 4).toUpperCase();

      const textWrap = document.createElement("div");
      textWrap.style.minWidth = "0";
      textWrap.style.flex = "1";

      const title = document.createElement("div");
      title.className = "sidebar-item-title";
      title.textContent = db.database_name || "Database";

      const sub = document.createElement("div");
      sub.className = "schema-item-sub";
      const tableCount = Array.isArray(db.tables) ? db.tables.length : 0;
      const totalRows = Number(db.total_records || 0).toLocaleString();
      sub.textContent = `${tableCount} tables · ${totalRows} rows`;

      textWrap.appendChild(title);
      textWrap.appendChild(sub);
      btn.appendChild(badge);
      btn.appendChild(textWrap);
      btn.addEventListener("click", () => openSchemaModal(db));

      li.appendChild(btn);
      els.schemaList.appendChild(li);
    }
  }

  function openSchemaModal(db) {
    if (!els.schemaModal || !els.schemaModalBody) return;
    const tableCount = Array.isArray(db.tables) ? db.tables.length : 0;
    const totalRows = Number(db.total_records || 0).toLocaleString();
    els.schemaModalTitle.textContent = db.database_name || "Database Schema";
    els.schemaModalSubtitle.textContent = `${(db.dialect || "database").toUpperCase()} · ${tableCount} tables · ${totalRows} total rows`;

    els.schemaModalBody.innerHTML = "";
    for (const table of db.tables || []) {
      const card = document.createElement("div");
      card.className = "schema-table-card";

      const head = document.createElement("div");
      head.className = "schema-table-head";
      head.innerHTML =
        `<span>${escapeHtml(table.table_name)}</span>` +
        `<span class="count-badge">${Number(table.record_count || 0).toLocaleString()} rows</span>`;
      card.appendChild(head);

      const colsWrap = document.createElement("div");
      colsWrap.className = "schema-col-list";
      const pkSet = new Set(table.primary_keys || []);
      for (const col of table.columns || []) {
        const pill = document.createElement("span");
        pill.className = "schema-col-pill";
        const keyMark = pkSet.has(col.name) ? '<span class="schema-key-badge">PK </span>' : "";
        pill.innerHTML = `${keyMark}${escapeHtml(col.name)} <span style="opacity:0.7">(${escapeHtml(col.type || "TEXT")})</span>`;
        colsWrap.appendChild(pill);
      }
      card.appendChild(colsWrap);

      if (Array.isArray(table.foreign_keys) && table.foreign_keys.length > 0) {
        const relList = document.createElement("ul");
        relList.className = "schema-rel-list";
        for (const fk of table.foreign_keys) {
          const li = document.createElement("li");
          li.textContent = `${fk.from_column} → ${fk.to_table}.${fk.to_column}`;
          relList.appendChild(li);
        }
        card.appendChild(relList);
      }
      els.schemaModalBody.appendChild(card);
    }

    els.schemaModal.hidden = false;
  }

  function closeSchemaModal() {
    if (els.schemaModal) {
      els.schemaModal.hidden = true;
    }
  }

  function createCopyButton(textToCopy, label = "Copy") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copy-btn";
    btn.textContent = label;
    btn.title = "Copy to clipboard";
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(textToCopy);
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = label;
        }, 1600);
      } catch (_) {
        showError("Unable to access clipboard in this browser.");
      }
    });
    return btn;
  }

  function renderMessages() {
    const activeConv = getActiveConversation();
    const messages = activeConv ? activeConv.messages || [] : state.draftMessages;

    els.activeChatTitle.textContent = activeConv
      ? activeConv.title || "Untitled conversation"
      : "New conversation";

    const hasMessages = messages.length > 0 || state.isGenerating;
    els.welcomeScreen.hidden = hasMessages;
    els.messagesContainer.hidden = !hasMessages;
    els.messagesContainer.innerHTML = "";

    for (const msg of messages) {
      const wrapper = document.createElement("article");
      wrapper.className = `message message-${msg.role === "user" ? "user" : "assistant"}`;

      if (msg.role === "user") {
        const bubble = document.createElement("div");
        bubble.className = "message-bubble";
        bubble.textContent = msg.content;
        wrapper.appendChild(bubble);
      } else {
        const header = document.createElement("div");
        header.className = "message-header";

        const roleLabel = document.createElement("span");
        roleLabel.className = "message-role";
        roleLabel.textContent = "Hyper-RAG";

        header.appendChild(roleLabel);
        if (msg.retrieval_mode || msg.route) {
          const modePill = document.createElement("span");
          modePill.className = "retrieval-mode-badge";
          modePill.textContent = msg.route
            ? `${msg.retrieval_mode || "hybrid"} · ${msg.route}`
            : msg.retrieval_mode;
          header.appendChild(modePill);
        }

        const actions = document.createElement("div");
        actions.className = "message-actions";
        actions.appendChild(createCopyButton(msg.content || "", "Copy answer"));

        header.appendChild(actions);

        const body = document.createElement("div");
        body.className = "markdown-body";
        body.innerHTML = renderMarkdown(msg.content || "");

        // Wire code block copy buttons
        const codeButtons = body.querySelectorAll(".code-copy-btn");
        codeButtons.forEach((btn) => {
          const pre = btn.closest(".code-block")?.querySelector("pre code");
          if (pre) {
            btn.addEventListener("click", async () => {
              try {
                await navigator.clipboard.writeText(pre.textContent || "");
                btn.textContent = "Copied";
                setTimeout(() => {
                  btn.textContent = "Copy";
                }, 1500);
              } catch (_) {
                showError("Unable to copy code block.");
              }
            });
          }
        });

        wrapper.appendChild(header);
        wrapper.appendChild(body);

        if (Array.isArray(msg.sources) && msg.sources.length > 0) {
          const sourcesSection = document.createElement("div");
          sourcesSection.className = "sources-section";

          const label = document.createElement("div");
          label.className = "sources-label";
          label.textContent = "Sources";

          const list = document.createElement("div");
          list.className = "sources-list";

          msg.sources.forEach((src, index) => {
            const hasSqlDetails =
              Boolean(src.table_name || src.record_id) ||
              (src.fields && typeof src.fields === "object" && Object.keys(src.fields).length > 0);

            if (hasSqlDetails) {
              const card = document.createElement("div");
              card.className = "source-evidence-card";

              const cardHeader = document.createElement("div");
              cardHeader.className = "source-evidence-header";

              const headerBadges = [
                `<span class="source-index">[${src.index || index + 1}]</span>`,
                `<span class="source-meta">${escapeHtml(src.document_name || src.source || "SQLite")}</span>`,
              ];
              if (src.table_name) {
                headerBadges.push(
                  `<span class="evidence-badge">Table: ${escapeHtml(src.table_name)}</span>`
                );
              }
              if (src.record_id) {
                headerBadges.push(
                  `<span class="evidence-badge">ID: ${escapeHtml(src.record_id)}</span>`
                );
              }
              cardHeader.innerHTML = headerBadges.join("");
              card.appendChild(cardHeader);

              if (src.fields && typeof src.fields === "object") {
                const entries = Object.entries(src.fields);
                if (entries.length > 0) {
                  const grid = document.createElement("div");
                  grid.className = "evidence-fields";
                  for (const [key, val] of entries) {
                    const fieldEl = document.createElement("span");
                    fieldEl.className = "evidence-field";
                    fieldEl.innerHTML =
                      `<span class="evidence-key">${escapeHtml(key)}:</span> ` +
                      `<span class="evidence-val">${escapeHtml(String(val))}</span>`;
                    grid.appendChild(fieldEl);
                  }
                  card.appendChild(grid);
                }
              }

              list.appendChild(card);
            } else {
              const chip = document.createElement("div");
              chip.className = "source-chip";
              const parts = [src.citation || src.document_name || src.source || "Document"];
              if (!src.citation && src.page !== undefined && src.page !== null) {
                parts.push(`p. ${src.page}`);
              }
              if (!src.citation && src.chunk_id !== undefined && src.chunk_id !== null) {
                parts.push(`chunk ${src.chunk_id}`);
              }
              chip.title = src.excerpt || parts.join(" • ");
              chip.innerHTML =
                `<span class="source-index">[${src.index || index + 1}]</span>` +
                `<span class="source-meta">${escapeHtml(parts.join(" · "))}</span>`;
              list.appendChild(chip);
            }
          });

          sourcesSection.appendChild(label);
          sourcesSection.appendChild(list);
          wrapper.appendChild(sourcesSection);
        }
      }

      els.messagesContainer.appendChild(wrapper);
    }

    if (state.isGenerating) {
      const loading = document.createElement("div");
      loading.className = "message message-assistant";
      loading.innerHTML =
        '<div class="message-header"><span class="message-role">Hyper-RAG</span></div>' +
        '<div class="loading-dots" aria-label="Generating answer">' +
        '<span class="dot"></span><span class="dot"></span><span class="dot"></span>' +
        "<span>Searching documents and generating answer...</span></div>";
      els.messagesContainer.appendChild(loading);
    }

    els.chatViewport.scrollTop = els.chatViewport.scrollHeight;
  }

  function renderAttachments() {
    els.attachmentList.innerHTML = "";
    els.attachmentList.hidden = state.attachments.length === 0;

    for (const item of state.attachments) {
      const chip = document.createElement("div");
      chip.className = `attachment-chip ${item.status}`;

      const info = document.createElement("div");
      info.className = "attachment-info";

      const nameRow = document.createElement("div");
      nameRow.className = "attachment-name-row";

      const extLabel = item.ext ? item.ext.replace(/^\./, "").toUpperCase() : "FILE";
      nameRow.innerHTML =
        `<span class="attachment-ext">${escapeHtml(extLabel)}</span>` +
        `<span class="attachment-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</span>`;

      const sub = document.createElement("div");
      sub.className = "attachment-sub";
      if (item.status === "uploading") {
        const stageText = item.stage ? ` · ${item.stage}` : ` · Uploading ${item.progress}%`;
        sub.textContent = `${formatFileSize(item.size)}${stageText}`;
      } else if (item.status === "success") {
        sub.textContent = `${formatFileSize(item.size)} · ${item.stage || "Ready for investigation"}`;
      } else if (item.status === "error") {
        sub.textContent = item.errorMessage || "Upload failed";
      } else {
        sub.textContent = formatFileSize(item.size);
      }

      info.appendChild(nameRow);
      info.appendChild(sub);

      if (item.status === "uploading") {
        const progress = document.createElement("div");
        progress.className = "attachment-progress";
        const bar = document.createElement("div");
        bar.className = "attachment-progress-bar";
        bar.style.width = `${item.progress}%`;
        progress.appendChild(bar);
        info.appendChild(progress);
      }

      if (item.status === "error" && item.jobId) {
        const retryBtn = document.createElement("button");
        retryBtn.type = "button";
        retryBtn.className = "attachment-retry-btn";
        retryBtn.textContent = "Retry";
        retryBtn.addEventListener("click", () => retryUploadJob(item));
        chip.appendChild(info);
        chip.appendChild(retryBtn);
      } else {
        chip.appendChild(info);
      }

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "attachment-remove";
      removeBtn.setAttribute("aria-label", `Remove ${item.name}`);
      removeBtn.title = "Remove attachment";
      removeBtn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M18 6 6 18M6 6l12 12" />' +
        "</svg>";
      removeBtn.addEventListener("click", () => removeAttachment(item.id));

      chip.appendChild(removeBtn);
      els.attachmentList.appendChild(chip);
    }
  }

  function updateSendButtonState() {
    const hasText = els.chatInput.value.trim().length > 0;
    els.sendBtn.disabled = !hasText || state.isGenerating;
  }

  function autoResizeInput() {
    els.chatInput.style.height = "auto";
    els.chatInput.style.height = `${Math.min(els.chatInput.scrollHeight, 180)}px`;
  }

  // ---------------------------------------------------------------------------
  // Actions
  // ---------------------------------------------------------------------------

  async function loadHealth() {
    try {
      const data = await apiRequest("/");
      if (Array.isArray(data.supported_formats) && data.supported_formats.length > 0) {
        state.supportedFormats = data.supported_formats.map((f) =>
          String(f).toLowerCase()
        );
        els.fileInput.setAttribute("accept", state.supportedFormats.join(","));
        els.dropOverlayFormats.textContent = `Supported formats: ${state.supportedFormats.join(", ")}`;
      } else {
        state.supportedFormats = null;
        els.fileInput.removeAttribute("accept");
      }

      const modules = data.modules || {};
      const allReady =
        modules.document_processing === "ready" &&
        modules.retrieval_engine === "ready" &&
        modules.generation === "ready";

      els.statusIndicator.className = `status-pill ${allReady ? "ready" : "partial"}`;
      els.statusText.textContent = allReady ? "Ready" : "Partial setup";
      els.statusIndicator.title =
        `Generation: ${modules.generation || "unknown"} | ` +
        `Retrieval: ${modules.retrieval_engine || "unknown"} | ` +
        `Processing: ${modules.document_processing || "unknown"}`;
    } catch (err) {
      els.statusIndicator.className = "status-pill error";
      els.statusText.textContent = "Offline";
      showError(`Unable to connect to backend: ${err.message}`);
    }
  }

  async function loadHistory() {
    try {
      const data = await apiRequest("/api/history");
      state.conversations = Array.isArray(data.conversations) ? data.conversations : [];
      if (
        state.activeConversationId &&
        !state.conversations.some((c) => c.id === state.activeConversationId)
      ) {
        state.activeConversationId = null;
      }
      renderConversations();
      renderMessages();
    } catch (err) {
      showError(`Failed to load conversation history: ${err.message}`);
    }
  }

  async function loadDocuments() {
    try {
      const data = await apiRequest("/api/documents");
      state.documents = Array.isArray(data.documents) ? data.documents : [];
      renderDocuments();
    } catch (err) {
      showError(`Failed to load documents: ${err.message}`);
    }
  }

  async function loadSchemas() {
    try {
      const data = await apiRequest("/api/schemas");
      state.schemas = Array.isArray(data.databases) ? data.databases : [];
      renderSchemas();
    } catch (_) {
      // Non-fatal on older/minimal test doubles without /api/schemas
    }
  }

  function startNewChat() {
    clearError();
    state.activeConversationId = null;
    state.draftMessages = [];
    renderConversations();
    renderMessages();
    if (isMobileViewport()) setMobileSidebarOpen(false);
    els.chatInput.focus();
  }

  function selectConversation(conversationId) {
    clearError();
    state.activeConversationId = conversationId;
    state.draftMessages = [];
    renderConversations();
    renderMessages();
    if (isMobileViewport()) setMobileSidebarOpen(false);
  }

  async function deleteConversation(conversationId) {
    clearError();
    try {
      await apiRequest(`/api/history/${encodeURIComponent(conversationId)}`, {
        method: "DELETE",
      });
      state.conversations = state.conversations.filter((c) => c.id !== conversationId);
      if (state.activeConversationId === conversationId) {
        state.activeConversationId = null;
        state.draftMessages = [];
      }
      renderConversations();
      renderMessages();
    } catch (err) {
      showError(`Could not delete conversation: ${err.message}`);
    }
  }

  async function deleteDocument(documentId) {
    clearError();
    try {
      await apiRequest(`/api/documents/${encodeURIComponent(documentId)}`, {
        method: "DELETE",
      });
      state.documents = state.documents.filter((d) => d.id !== documentId);
      renderDocuments();
      await loadSchemas();
    } catch (err) {
      showError(err.message);
    }
  }

  async function sendQuestion(rawText) {
    const question = rawText.trim();
    if (!question || state.isGenerating) return;

    clearError();
    state.isGenerating = true;
    els.chatInput.value = "";
    autoResizeInput();
    updateSendButtonState();

    const activeConv = getActiveConversation();
    const priorMessages = activeConv ? activeConv.messages || [] : state.draftMessages;
    const historyPayload = priorMessages.map((m) => ({
      role: m.role,
      content: m.content,
    }));

    // Optimistically display user message
    const userMsg = { role: "user", content: question };
    if (activeConv) {
      activeConv.messages = [...(activeConv.messages || []), userMsg];
    } else {
      state.draftMessages = [...state.draftMessages, userMsg];
    }
    renderMessages();

    try {
      const response = await apiRequest("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: question,
          conversation_id: state.activeConversationId,
          history: historyPayload,
        }),
      });

      const convId = response.conversation_id;
      const assistantMsg = {
        role: "assistant",
        content: response.answer,
        sources: Array.isArray(response.sources) ? response.sources : [],
        retrieval_mode: response.retrieval_mode || null,
        route: response.route || null,
      };

      let targetConv = state.conversations.find((c) => c.id === convId);
      if (!targetConv) {
        targetConv = {
          id: convId,
          title: response.title || deriveConversationTitle(question),
          messages: [...state.draftMessages, assistantMsg],
        };
        state.conversations.unshift(targetConv);
      } else {
        targetConv.title = response.title || targetConv.title;
        targetConv.messages = [...(targetConv.messages || []), assistantMsg];
      }

      state.activeConversationId = convId;
      state.draftMessages = [];
      renderConversations();
    } catch (err) {
      showError(err.message);
      // Roll back optimistic message if request failed before persistence
      if (activeConv) {
        activeConv.messages = activeConv.messages.slice(0, -1);
      } else {
        state.draftMessages = state.draftMessages.slice(0, -1);
      }
      els.chatInput.value = question;
      autoResizeInput();
    } finally {
      state.isGenerating = false;
      renderMessages();
      updateSendButtonState();
    }
  }

  function removeAttachment(attachmentId) {
    const idx = state.attachments.findIndex((a) => a.id === attachmentId);
    if (idx === -1) return;
    const item = state.attachments[idx];
    if (item.xhr && item.status === "uploading") {
      item.xhr.abort();
    }
    state.attachments.splice(idx, 1);
    renderAttachments();
  }

  function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    clearError();

    for (const file of files) {
      const ext = getFileExtension(file.name);
      const attachment = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        file,
        name: file.name,
        ext,
        size: file.size,
        progress: 0,
        status: "uploading",
        stage: "Detecting source",
        jobId: null,
        errorMessage: null,
        xhr: null,
      };

      if (
        Array.isArray(state.supportedFormats) &&
        state.supportedFormats.length > 0 &&
        !state.supportedFormats.includes(ext)
      ) {
        attachment.status = "error";
        attachment.errorMessage = `Unsupported format (${ext || "unknown"}). Allowed: ${state.supportedFormats.join(", ")}`;
        state.attachments.push(attachment);
        renderAttachments();
        continue;
      }

      state.attachments.push(attachment);
      renderAttachments();
      performSingleUpload(attachment);
    }
  }

  async function retryUploadJob(attachment) {
    if (!attachment.jobId) return;
    attachment.status = "uploading";
    attachment.stage = "Retrying ingestion";
    attachment.progress = 35;
    attachment.errorMessage = null;
    renderAttachments();
    try {
      await apiRequest(`/api/jobs/${encodeURIComponent(attachment.jobId)}/retry`, {
        method: "POST",
      });
      attachment.status = "success";
      attachment.stage = "Ready for investigation";
      attachment.progress = 100;
      renderAttachments();
      await Promise.all([loadDocuments(), loadSchemas()]);
    } catch (err) {
      attachment.status = "error";
      attachment.errorMessage = err.message || "Retry failed.";
      renderAttachments();
      showError(attachment.errorMessage);
    }
  }

  function performSingleUpload(attachment) {
    const formData = new FormData();
    formData.append("files", attachment.file, attachment.name);

    const xhr = new XMLHttpRequest();
    attachment.xhr = xhr;
    xhr.open("POST", "/api/upload", true);

    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) {
        attachment.progress = Math.round((event.loaded / event.total) * 100);
        attachment.stage = attachment.progress < 100 ? `Uploading ${attachment.progress}%` : "Indexing source";
        renderAttachments();
      }
    });

    xhr.addEventListener("load", async () => {
      let payload = null;
      try {
        payload = JSON.parse(xhr.responseText || "{}");
      } catch (_) {
        payload = {};
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        const jobs = Array.isArray(payload.jobs) ? payload.jobs : [];
        const matchedJob = jobs[0];
        attachment.status = "success";
        attachment.progress = 100;
        attachment.jobId = matchedJob ? matchedJob.job_id : null;
        attachment.stage = matchedJob ? matchedJob.stage : "Ready for investigation";
        renderAttachments();
        await Promise.all([loadDocuments(), loadSchemas()]);
      } else {
        attachment.status = "error";
        attachment.errorMessage =
          payload.detail || payload.message || `Upload failed (${xhr.status})`;
        try {
          const jobsData = await apiRequest("/api/jobs");
          const failed = (jobsData.jobs || []).find(
            (j) => j.filename === attachment.name && j.status === "failed"
          );
          if (failed) {
            attachment.jobId = failed.job_id;
          }
        } catch (_) {
          // Ignore job lookup error when showing original upload error
        }
        renderAttachments();
        showError(attachment.errorMessage);
      }
    });

    xhr.addEventListener("error", () => {
      attachment.status = "error";
      attachment.errorMessage = "Network error during upload.";
      renderAttachments();
      showError(attachment.errorMessage);
    });

    xhr.send(formData);
  }

  // ---------------------------------------------------------------------------
  // Event Wiring
  // ---------------------------------------------------------------------------

  els.sidebarToggleBtn.addEventListener("click", toggleSidebar);
  els.sidebarCloseBtn.addEventListener("click", () => setMobileSidebarOpen(false));
  els.sidebarBackdrop.addEventListener("click", () => setMobileSidebarOpen(false));
  els.newChatBtn.addEventListener("click", startNewChat);
  els.errorBannerClose.addEventListener("click", clearError);

  els.historySearchInput.addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderConversations();
  });

  document.querySelectorAll(".suggestion-card").forEach((card) => {
    card.addEventListener("click", () => {
      const question = card.getAttribute("data-question");
      if (question) {
        sendQuestion(question);
      }
    });
  });

  els.chatInput.addEventListener("input", () => {
    autoResizeInput();
    updateSendButtonState();
  });

  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!els.sendBtn.disabled) {
        sendQuestion(els.chatInput.value);
      }
    }
  });

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuestion(els.chatInput.value);
  });

  els.attachBtn.addEventListener("click", () => {
    els.fileInput.click();
  });

  els.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      uploadFiles(e.target.files);
      e.target.value = "";
    }
  });

  // Drag and drop on main area
  els.mainArea.addEventListener("dragenter", (e) => {
    e.preventDefault();
    state.dragDepth += 1;
    els.dropOverlay.hidden = false;
  });

  els.mainArea.addEventListener("dragover", (e) => {
    e.preventDefault();
  });

  els.mainArea.addEventListener("dragleave", (e) => {
    e.preventDefault();
    state.dragDepth = Math.max(0, state.dragDepth - 1);
    if (state.dragDepth === 0) {
      els.dropOverlay.hidden = true;
    }
  });

  els.mainArea.addEventListener("drop", (e) => {
    e.preventDefault();
    state.dragDepth = 0;
    els.dropOverlay.hidden = true;
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  if (els.schemaModalClose) {
    els.schemaModalClose.addEventListener("click", closeSchemaModal);
  }
  if (els.schemaModalBackdrop) {
    els.schemaModalBackdrop.addEventListener("click", closeSchemaModal);
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeSchemaModal();
      if (isMobileViewport()) {
        setMobileSidebarOpen(false);
      }
    }
  });

  function applyTheme(theme) {
    const resolved = normalizeTheme(theme);
    if (resolved === "default") {
      document.documentElement.removeAttribute("data-theme");
    } else {
      document.documentElement.setAttribute("data-theme", resolved);
    }
    if (els.themeSelect) {
      els.themeSelect.value = resolved;
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, resolved);
    } catch (_) {
      // Ignore storage errors in private/restricted browsing modes.
    }
  }

  function initTheme() {
    let savedTheme = "default";
    try {
      savedTheme = localStorage.getItem(THEME_STORAGE_KEY) || "default";
    } catch (_) {
      savedTheme = "default";
    }
    applyTheme(savedTheme);
  }

  // Initial load
  initTheme();
  if (els.themeSelect) {
    els.themeSelect.addEventListener("change", (e) => applyTheme(e.target.value));
  }
  loadHealth();
  loadHistory();
  loadDocuments();
  loadSchemas();
  updateSendButtonState();
})();
