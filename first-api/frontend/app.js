(() => {
  "use strict";

  const state = {
    mode: "rag", // "rag" | "retrieve"
    streaming: true,
    topK: 4,
    threshold: 0.25,
    chatHistory: [],
    isBusy: false,
    abortController: null,
    groqConfigured: true,
  };

  // DOM References
  const el = {
    sidebar: document.getElementById("sidebar"),
    backdrop: document.getElementById("sidebar-backdrop"),
    openSidebarBtn: document.getElementById("open-sidebar-btn"),
    closeSidebarBtn: document.getElementById("close-sidebar-btn"),
    dropzone: document.getElementById("dropzone"),
    dropzoneIcon: document.getElementById("dropzone-icon"),
    dropzoneCopy: document.querySelector(".dropzone-copy"),
    dropzoneProgress: document.getElementById("dropzone-progress"),
    dropzoneProgressText: document.getElementById("dropzone-progress-text"),
    fileInput: document.getElementById("file-input"),
    documentList: document.getElementById("document-list"),
    chunkBadge: document.getElementById("chunk-badge"),
    reindexBtn: document.getElementById("reindex-btn"),
    resetIndexBtn: document.getElementById("reset-index-btn"),
    topKInput: document.getElementById("top-k-input"),
    topKValue: document.getElementById("top-k-value"),
    thresholdInput: document.getElementById("threshold-input"),
    thresholdValue: document.getElementById("threshold-value"),
    streamToggle: document.getElementById("stream-toggle"),
    statusDot: document.getElementById("status-dot"),
    statusText: document.getElementById("status-text"),
    modelMeta: document.getElementById("model-meta"),
    groqWarning: document.getElementById("groq-warning"),
    newChatBtn: document.getElementById("new-chat-btn"),
    chatViewport: document.getElementById("chat-viewport"),
    emptyState: document.getElementById("empty-state"),
    messages: document.getElementById("messages"),
    starterGrid: document.getElementById("starter-grid"),
    composerForm: document.getElementById("composer-form"),
    questionInput: document.getElementById("question-input"),
    modeRagBtn: document.getElementById("mode-rag-btn"),
    modeRetrieveBtn: document.getElementById("mode-retrieve-btn"),
    sendBtn: document.getElementById("send-btn"),
    sendIcon: document.getElementById("send-icon"),
    stopIcon: document.getElementById("stop-icon"),
    jumpBtn: document.getElementById("jump-btn"),
    toastContainer: document.getElementById("toast-container"),
  };

  /* ------------------------------------------------------------------------
     Helpers
     ------------------------------------------------------------------------ */

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    el.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 200ms ease";
      setTimeout(() => toast.remove(), 220);
    }, 3600);
  }

  // Follow new text only while the reader is already at the bottom
  let pinned = true;

  function scrollToBottom(force = false) {
    if (force) pinned = true;
    if (pinned) el.chatViewport.scrollTop = el.chatViewport.scrollHeight;
    el.jumpBtn.hidden = pinned;
  }

  // Copy / Try again buttons under a finished reply
  function addActions(msg, question, answer) {
    const bar = document.createElement("div");
    bar.className = "msg-actions";
    const add = (label, action, onClick) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.dataset.action = action;
      b.addEventListener("click", () => onClick(b));
      bar.appendChild(b);
    };
    if (answer) {
      add("Copy answer", "copy", async (b) => {
        try {
          await navigator.clipboard.writeText(answer);
          b.textContent = "Copied";
          setTimeout(() => (b.textContent = "Copy answer"), 1500);
        } catch {
          showToast(
            "Couldn’t copy. Select the text and copy it manually.",
            "error",
          );
        }
      });
    }
    add("Try again", "retry", () => {
      if (state.isBusy) return;
      const last = state.chatHistory[state.chatHistory.length - 1];
      if (answer && last && last.content === answer)
        state.chatHistory.splice(-2);
      msg.root.previousElementSibling?.remove();
      msg.root.remove();
      submitQuestion(question, true);
    });
    msg.body.after(bar);
  }

  function setBusy(busy) {
    state.isBusy = busy;
    el.sendIcon.hidden = busy;
    el.stopIcon.hidden = !busy;
    el.sendBtn.classList.toggle("is-stop", busy);
    el.sendBtn.setAttribute(
      "aria-label",
      busy ? "Stop generation" : "Send question",
    );
  }

  function renderMarkdown(rawText, messageId) {
    if (!rawText) return "";

    // Extract fenced code blocks first
    const codeBlocks = [];
    let text = rawText.replace(/```(\w*)\n([\s\S]*?)```/g, (_, _lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(
        `<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`,
      );
      return `@@CODEBLOCK_${idx}@@`;
    });

    text = escapeHtml(text);

    // Inline code
    text = text.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold & italic
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");

    // Turn [Source 1] or [Source 1, Source 2] into clickable pills
    text = text.replace(
      /[\[【]\s*Source\s*(\d+(?:\s*,\s*(?:Source\s*)?\d+)*)[^\]】\n]*[\]】]/gi,
      (_, group) => {
        const nums = group.match(/\d+/g) || [];
        return nums
          .map(
            (n) =>
              `<button type="button" class="citation-pill" data-msg="${messageId}" data-source="${n}">[${n}]</button>`,
          )
          .join("");
      },
    );

    // Headings
    text = text.replace(/^#{1,6}\s+(.+)$/gm, "<h3>$1</h3>");

    // Convert paragraphs and lists
    const lines = text.split("\n");
    const htmlParts = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        htmlParts.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        htmlParts.push("</ol>");
        inOl = false;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        closeLists();
        continue;
      }
      if (/^@@CODEBLOCK_\d+@@$/.test(line)) {
        closeLists();
        htmlParts.push(line);
        continue;
      }
      const ulMatch = line.match(/^[-*]\s+(.+)/);
      const olMatch = line.match(/^\d+\.\s+(.+)/);
      if (ulMatch) {
        if (inOl) {
          htmlParts.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          htmlParts.push("<ul>");
          inUl = true;
        }
        htmlParts.push(`<li>${ulMatch[1]}</li>`);
      } else if (olMatch) {
        if (inUl) {
          htmlParts.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          htmlParts.push("<ol>");
          inOl = true;
        }
        htmlParts.push(`<li>${olMatch[1]}</li>`);
      } else if (line.startsWith("<h3>")) {
        closeLists();
        htmlParts.push(line);
      } else {
        closeLists();
        htmlParts.push(`<p>${line}</p>`);
      }
    }
    closeLists();

    let output = htmlParts.join("");
    codeBlocks.forEach((block, idx) => {
      output = output.replace(`@@CODEBLOCK_${idx}@@`, () => block);
    });
    return output;
  }

  /* ------------------------------------------------------------------------
     API Calls: Status & Documents
     ------------------------------------------------------------------------ */

  async function fetchStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      state.groqConfigured = data.groq_configured;
      el.groqWarning.hidden = data.groq_configured;
      el.chunkBadge.textContent = `${data.indexed_chunks} chunk${data.indexed_chunks === 1 ? "" : "s"}`;
      el.modelMeta.textContent = `${data.groq_model} · ${data.embedding_model} · ${data.vector_store}`;

      if (data.groq_configured) {
        el.statusDot.className = "status-dot online";
        el.statusText.textContent = "Ready";
      } else {
        el.statusDot.className = "status-dot warn";
        el.statusText.textContent = "API key needed";
      }

      // Sync default sliders only on initial load
      if (!el.topKInput.dataset.initialized) {
        state.topK = data.top_k;
        el.topKInput.value = String(data.top_k);
        el.topKValue.textContent = String(data.top_k);
        el.topKInput.dataset.initialized = "1";

        state.threshold = data.score_threshold;
        el.thresholdInput.value = String(data.score_threshold);
        el.thresholdValue.textContent = Number(data.score_threshold).toFixed(2);
      }
    } catch {
      el.statusDot.className = "status-dot offline";
      el.statusText.textContent = "Server unreachable";
    }
  }

  async function fetchDocuments() {
    try {
      const res = await fetch("/api/documents");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      el.chunkBadge.textContent = `${data.total_chunks} chunk${data.total_chunks === 1 ? "" : "s"}`;
      renderDocuments(data.documents || []);
    } catch {
      el.documentList.innerHTML = `<li class="doc-empty">Unable to load documents.</li>`;
    }
  }

  function renderDocuments(docs) {
    if (!docs.length) {
      el.documentList.innerHTML = `<li class="doc-empty">No documents uploaded yet.</li>`;
      return;
    }

    el.documentList.innerHTML = docs
      .map(
        (doc) => `
        <li class="doc-item" data-name="${escapeHtml(doc.name)}">
          <span class="doc-ext" data-ext="${escapeHtml(doc.extension)}">${escapeHtml(doc.extension)}</span>
          <div class="doc-meta">
            <span class="doc-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</span>
            <span class="doc-size">${formatBytes(doc.size_bytes)}</span>
          </div>
          <button
            class="doc-delete-btn"
            type="button"
            data-delete="${escapeHtml(doc.name)}"
            aria-label="Delete ${escapeHtml(doc.name)}"
            title="Remove file &amp; its indexed chunks"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polyline points="3 6 5 6 21 6" />
              <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
              <path d="M10 11v6" /><path d="M14 11v6" />
            </svg>
          </button>
        </li>`,
      )
      .join("");
  }

  function setUploading(uploading, label = "Uploading & indexing…") {
    el.dropzone.classList.toggle("is-uploading", uploading);
    el.dropzoneIcon.hidden = uploading;
    el.dropzoneCopy.hidden = uploading;
    el.dropzoneProgress.hidden = !uploading;
    el.dropzoneProgressText.textContent = label;
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));

    setUploading(
      true,
      files.length === 1
        ? `Indexing ${files[0].name}…`
        : `Indexing ${files.length} files…`,
    );
    try {
      const res = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Upload failed (HTTP ${res.status})`);
      }
      showToast(
        `Indexed ${data.uploaded.length} file${data.uploaded.length === 1 ? "" : "s"} (${data.total_chunks_indexed} chunks).`,
        "success",
      );
      await Promise.all([fetchDocuments(), fetchStatus()]);
    } catch (err) {
      showToast(err.message || "Upload failed.", "error");
    } finally {
      setUploading(false);
      el.fileInput.value = "";
    }
  }

  async function deleteDocument(filename) {
    try {
      const res = await fetch(
        `/api/documents/${encodeURIComponent(filename)}`,
        {
          method: "DELETE",
        },
      );
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Delete failed.");
      }
      showToast(`Removed ${filename}.`, "info");
      await Promise.all([fetchDocuments(), fetchStatus()]);
    } catch (err) {
      showToast(err.message || "Could not delete document.", "error");
    }
  }

  async function reindexAll() {
    el.reindexBtn.disabled = true;
    el.reindexBtn.textContent = "Indexing…";
    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reset: false }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Re-indexing failed.");
      showToast(
        `Re-indexed ${data.files_loaded} file(s) · ${data.chunks_indexed} chunks.`,
        "success",
      );
      await Promise.all([fetchDocuments(), fetchStatus()]);
    } catch (err) {
      showToast(err.message || "Re-indexing failed.", "error");
    } finally {
      el.reindexBtn.disabled = false;
      el.reindexBtn.textContent = "Re-index";
    }
  }

  async function resetIndex() {
    if (
      !window.confirm(
        "Clear all indexed vectors from pgvector? Your files on disk will stay.",
      )
    ) {
      return;
    }
    try {
      const res = await fetch("/api/reset", { method: "POST" });
      if (!res.ok) throw new Error("Reset failed.");
      showToast("Vector index cleared.", "info");
      await Promise.all([fetchDocuments(), fetchStatus()]);
    } catch (err) {
      showToast(err.message || "Could not clear index.", "error");
    }
  }

  /* ------------------------------------------------------------------------
     Messages & Sources Rendering
     ------------------------------------------------------------------------ */

  let messageCounter = 0;

  function appendUserMessage(text) {
    el.emptyState.hidden = true;
    const wrapper = document.createElement("div");
    wrapper.className = "message user";
    wrapper.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
    el.messages.appendChild(wrapper);
    scrollToBottom();
  }

  function createAssistantMessage(roleLabel = "Assistant") {
    el.emptyState.hidden = true;
    const msgId = `msg-${++messageCounter}`;
    const wrapper = document.createElement("div");
    wrapper.className = "message assistant";
    wrapper.id = msgId;
    wrapper.innerHTML = `
      <div class="assistant-card">
        <div class="assistant-header">
          <span class="assistant-role">${escapeHtml(roleLabel)}</span>
          <span class="assistant-meta"></span>
        </div>
        <div class="assistant-body">
          <div class="thinking-row">
            <span class="spinner" aria-hidden="true"></span>
            <span>Searching knowledge base&hellip;</span>
          </div>
        </div>
        <div class="sources-section" hidden></div>
      </div>
    `;
    el.messages.appendChild(wrapper);
    scrollToBottom();

    return {
      id: msgId,
      root: wrapper,
      body: wrapper.querySelector(".assistant-body"),
      meta: wrapper.querySelector(".assistant-meta"),
      sourcesSection: wrapper.querySelector(".sources-section"),
    };
  }

  function renderSources(msg, sources, defaultOpen = false) {
    if (!sources || !sources.length) {
      msg.sourcesSection.hidden = true;
      return;
    }

    const listHtml = sources
      .map((src) => {
        const pct = Math.round(src.score * 100);
        const location = src.page ? `${src.source}, p.${src.page}` : src.source;
        return `
          <article class="source-item" data-source-idx="${src.index}">
            <div class="source-top">
              <span class="source-title">
                <span class="source-num">${src.index}</span>
                <span>${escapeHtml(location)}</span>
              </span>
              <span class="source-score-wrap">
                <span class="score-bar"><span class="score-fill" style="width:${pct}%"></span></span>
                <span class="score-label">${src.score.toFixed(3)}</span>
              </span>
            </div>
            <p class="source-snippet">${escapeHtml(src.content)}</p>
          </article>
        `;
      })
      .join("");

    msg.sourcesSection.hidden = false;
    msg.sourcesSection.innerHTML = `
      <button type="button" class="sources-toggle" aria-expanded="${defaultOpen ? "true" : "false"}">
        <span>${defaultOpen ? "▾" : "▸"}</span>
        <span>${sources.length} source${sources.length === 1 ? "" : "s"} retrieved</span>
      </button>
      <div class="sources-list" ${defaultOpen ? "" : "hidden"}>${listHtml}</div>
    `;

    const toggleBtn = msg.sourcesSection.querySelector(".sources-toggle");
    const listEl = msg.sourcesSection.querySelector(".sources-list");
    toggleBtn.addEventListener("click", () => {
      const willOpen = listEl.hidden;
      listEl.hidden = !willOpen;
      toggleBtn.setAttribute("aria-expanded", String(willOpen));
      toggleBtn.firstElementChild.textContent = willOpen ? "▾" : "▸";
    });
  }

  function highlightSource(msgId, sourceIdx) {
    const msgEl = document.getElementById(msgId);
    if (!msgEl) return;
    const listEl = msgEl.querySelector(".sources-list");
    const toggleBtn = msgEl.querySelector(".sources-toggle");
    if (listEl && listEl.hidden) {
      listEl.hidden = false;
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", "true");
        toggleBtn.firstElementChild.textContent = "▾";
      }
    }
    msgEl
      .querySelectorAll(".source-item")
      .forEach((node) => node.classList.remove("highlighted"));
    const target = msgEl.querySelector(
      `.source-item[data-source-idx="${sourceIdx}"]`,
    );
    if (target) {
      target.classList.add("highlighted");
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      setTimeout(() => target.classList.remove("highlighted"), 2200);
    }
  }

  /* ------------------------------------------------------------------------
     Querying (RAG sync, RAG SSE stream, Search-only)
     ------------------------------------------------------------------------ */

  async function runRetrieveOnly(question) {
    const msg = createAssistantMessage("Retrieved Passages");
    try {
      const res = await fetch("/api/retrieve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          top_k: state.topK,
          score_threshold: state.threshold,
        }),
        signal: state.abortController.signal,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Retrieval failed.");

      if (!data.sources.length) {
        msg.body.innerHTML = `<p>No matching passages found above relevance <code>${state.threshold.toFixed(2)}</code>. Try lowering the threshold or uploading more documents.</p>`;
      } else {
        msg.body.innerHTML = `<p>Found <strong>${data.sources.length}</strong> relevant passage${data.sources.length === 1 ? "" : "s"} without calling Groq.</p>`;
        renderSources(msg, data.sources, true);
      }
      addActions(msg, question, "");
      msg.meta.textContent = "search only";
    } catch (err) {
      if (err.name === "AbortError") {
        msg.body.innerHTML = `<p class="assistant-meta">Search cancelled.</p>`;
      } else {
        msg.body.innerHTML = `<div class="assistant-error">${escapeHtml(err.message)}</div>`;
      }
      addActions(msg, question, "");
    }
  }

  async function runRagSync(question) {
    const msg = createAssistantMessage("Assistant");
    const historyWindow = state.chatHistory.slice(-8);
    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          top_k: state.topK,
          score_threshold: state.threshold,
          chat_history: historyWindow,
        }),
        signal: state.abortController.signal,
      });
      const data = await res.json();
      if (!res.ok)
        throw new Error(data.detail || `Query failed (HTTP ${res.status})`);

      msg.body.innerHTML = renderMarkdown(data.answer, msg.id);
      renderSources(msg, data.sources, false);
      addActions(msg, question, data.answer);
      const tokens =
        data.usage && data.usage.total_tokens
          ? `${data.usage.total_tokens} tok`
          : "";
      msg.meta.textContent = [data.model, tokens].filter(Boolean).join(" · ");

      if (data.sources && data.sources.length) {
        state.chatHistory.push({ role: "user", content: question });
        state.chatHistory.push({ role: "assistant", content: data.answer });
      }
    } catch (err) {
      if (err.name === "AbortError") {
        msg.body.innerHTML = `<p class="assistant-meta">Generation cancelled.</p>`;
      } else {
        msg.body.innerHTML = `<div class="assistant-error">${escapeHtml(err.message)}</div>`;
      }
      addActions(msg, question, "");
    }
  }

  async function runRagStream(question) {
    const msg = createAssistantMessage("Assistant");
    const historyWindow = state.chatHistory.slice(-8);
    let answer = "";
    let sources = [];
    let modelName = "";

    try {
      const res = await fetch("/api/query/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          top_k: state.topK,
          score_threshold: state.threshold,
          chat_history: historyWindow,
        }),
        signal: state.abortController.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(
          errData.detail || `Streaming failed (HTTP ${res.status})`,
        );
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      msg.body.classList.add("is-streaming");
      let frameId = 0;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let eventType = "message";
          let dataRaw = "";
          for (const line of lines) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
          }
          if (!dataRaw) continue;
          const payload = JSON.parse(dataRaw);

          if (eventType === "sources") {
            sources = payload.sources || [];
            renderSources(msg, sources, false);
          } else if (eventType === "token") {
            answer += payload.token || "";
            frameId ||= requestAnimationFrame(() => {
              frameId = 0;
              if (!msg.body.classList.contains("is-streaming")) return;
              msg.body.innerHTML = renderMarkdown(answer, msg.id);
              scrollToBottom();
            });
          } else if (eventType === "done") {
            modelName = payload.model || "";
          } else if (eventType === "error") {
            throw new Error(payload.detail || "Streaming error.");
          }
        }
      }

      msg.body.classList.remove("is-streaming");
      msg.body.innerHTML = renderMarkdown(answer, msg.id);
      if (modelName) msg.meta.textContent = modelName;
      addActions(msg, question, answer);

      if (sources.length && answer.trim()) {
        state.chatHistory.push({ role: "user", content: question });
        state.chatHistory.push({ role: "assistant", content: answer });
      }
    } catch (err) {
      msg.body.classList.remove("is-streaming");
      if (err.name === "AbortError") {
        msg.body.innerHTML =
          renderMarkdown(answer, msg.id) +
          `<p class="assistant-meta">Stopped.</p>`;
      } else {
        // keep whatever had already arrived
        msg.body.innerHTML =
          renderMarkdown(answer, msg.id) +
          `<div class="assistant-error">${escapeHtml(err.message)}</div>`;
      }
      addActions(msg, question, answer);
    }
  }

  async function submitQuestion(rawQuestion, keepDraft = false) {
    const question = rawQuestion.trim();
    if (!question || state.isBusy) return;

    if (!keepDraft) el.questionInput.value = "";
    autoResizeTextarea();
    appendUserMessage(question);

    scrollToBottom(true);
    state.abortController = new AbortController();
    setBusy(true);

    try {
      if (state.mode === "retrieve") {
        await runRetrieveOnly(question);
      } else if (state.streaming) {
        await runRagStream(question);
      } else {
        await runRagSync(question);
      }
    } finally {
      setBusy(false);
      state.abortController = null;
      scrollToBottom();
    }
  }

  function autoResizeTextarea() {
    el.questionInput.style.height = "auto";
    el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 180)}px`;
  }

  function clearConversation() {
    if (state.abortController) state.abortController.abort();
    state.chatHistory = [];
    el.messages.innerHTML = "";
    el.emptyState.hidden = false;
    el.questionInput.focus();
  }

  function toggleSidebar(open) {
    el.sidebar.classList.toggle("open", open);
    el.backdrop.classList.toggle("open", open);
  }

  /* ------------------------------------------------------------------------
     Event Bindings
     ------------------------------------------------------------------------ */

  el.openSidebarBtn.addEventListener("click", () => toggleSidebar(true));
  el.closeSidebarBtn.addEventListener("click", () => toggleSidebar(false));
  el.backdrop.addEventListener("click", () => toggleSidebar(false));

  el.fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropzone.classList.add("is-dragging");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("is-dragging");
    });
  });

  el.dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });

  el.documentList.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-delete]");
    if (!btn) return;
    deleteDocument(btn.dataset.delete);
  });

  el.reindexBtn.addEventListener("click", reindexAll);
  el.resetIndexBtn.addEventListener("click", resetIndex);
  el.newChatBtn.addEventListener("click", clearConversation);

  el.topKInput.addEventListener("input", () => {
    state.topK = Number(el.topKInput.value);
    el.topKValue.textContent = String(state.topK);
  });

  el.thresholdInput.addEventListener("input", () => {
    state.threshold = Number(el.thresholdInput.value);
    el.thresholdValue.textContent = state.threshold.toFixed(2);
  });

  el.streamToggle.addEventListener("change", () => {
    state.streaming = el.streamToggle.checked;
  });

  [el.modeRagBtn, el.modeRetrieveBtn].forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      el.modeRagBtn.classList.toggle("active", state.mode === "rag");
      el.modeRagBtn.setAttribute("aria-pressed", String(state.mode === "rag"));
      el.modeRetrieveBtn.classList.toggle("active", state.mode === "retrieve");
      el.modeRetrieveBtn.setAttribute(
        "aria-pressed",
        String(state.mode === "retrieve"),
      );
      el.questionInput.placeholder =
        state.mode === "rag"
          ? "Ask a question about your uploaded documents…"
          : "Search for relevant passages without calling Groq…";
    });
  });

  el.starterGrid.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-prompt]");
    if (!chip) return;
    submitQuestion(chip.dataset.prompt);
  });

  el.messages.addEventListener("click", (e) => {
    const pill = e.target.closest(".citation-pill");
    if (!pill) return;
    highlightSource(pill.dataset.msg, pill.dataset.source);
  });

  el.questionInput.addEventListener("input", autoResizeTextarea);
  el.questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      submitQuestion(el.questionInput.value);
    }
  });

  el.composerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (state.isBusy && state.abortController) {
      state.abortController.abort();
      return;
    }
    submitQuestion(el.questionInput.value);
  });

  el.chatViewport.addEventListener("scroll", () => {
    const v = el.chatViewport;
    pinned = v.scrollHeight - v.scrollTop - v.clientHeight < 60;
    el.jumpBtn.hidden = pinned;
  });
  el.jumpBtn.addEventListener("click", () => scrollToBottom(true));

  // Esc closes the sidebar or stops a reply; "/" jumps to the question box
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (el.sidebar.classList.contains("open")) toggleSidebar(false);
      else state.abortController?.abort();
    } else if (
      e.key === "/" &&
      !/INPUT|TEXTAREA/.test(document.activeElement.tagName)
    ) {
      e.preventDefault();
      el.questionInput.focus();
    }
  });

  // Boot
  fetchStatus();
  fetchDocuments();
})();
