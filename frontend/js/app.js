const chatStream = document.getElementById("chatStream");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const quickChips = document.getElementById("quickChips");
const installBtn = document.getElementById("installBtn");

const history = [];
let deferredPrompt = null;

if (new URLSearchParams(window.location.search).get("embed") === "1") {
  document.body.classList.add("is-embed");
}

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  deferredPrompt = event;
  if (installBtn) {
    installBtn.hidden = false;
  }
});

if (installBtn) {
  installBtn.addEventListener("click", async () => {
    if (!deferredPrompt) return;
    deferredPrompt.prompt();
    await deferredPrompt.userChoice;
    deferredPrompt = null;
    installBtn.hidden = true;
  });
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderMarkdownLite(raw) {
  const escaped = escapeHtml(raw);
  const lines = escaped.split(/\r?\n/);
  const htmlParts = [];
  let inList = false;

  const formatInline = (str) =>
    str
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

  for (const line of lines) {
    const trimmed = line.trim();
    const bulletMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (bulletMatch) {
      if (!inList) {
        htmlParts.push("<ul>");
        inList = true;
      }
      htmlParts.push(`<li>${formatInline(bulletMatch[1])}</li>`);
    } else {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      if (trimmed) {
        htmlParts.push(`<p>${formatInline(trimmed)}</p>`);
      }
    }
  }
  if (inList) {
    htmlParts.push("</ul>");
  }
  return htmlParts.join("") || `<p>${escaped}</p>`;
}

function appendMessage(role, text, citations = []) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  if (role === "user") {
    bubble.textContent = text;
  } else {
    bubble.innerHTML = renderMarkdownLite(text);
  }
  row.appendChild(bubble);

  if (role === "assistant" && Array.isArray(citations) && citations.length > 0) {
    const citeWrap = document.createElement("div");
    citeWrap.className = "citations-wrap";
    for (const c of citations) {
      const pill = document.createElement("span");
      pill.className = "citation-pill";
      const label = c.section ? `${c.source_file} · ${c.section}` : c.source_file;
      pill.textContent = `Source: ${label}`;
      citeWrap.appendChild(pill);
    }
    row.appendChild(citeWrap);
  }

  chatStream.appendChild(row);
  chatStream.scrollTop = chatStream.scrollHeight;
  return row;
}

function appendTypingIndicator() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `
    <div class="msg-bubble">
      <div class="typing-dots" aria-label="Searching Ali Cafe knowledge base">
        <span></span><span></span><span></span>
      </div>
    </div>
  `;
  chatStream.appendChild(row);
  chatStream.scrollTop = chatStream.scrollHeight;
  return row;
}

async function sendQuestion(question) {
  const clean = question.trim();
  if (!clean) return;

  appendMessage("user", clean);
  chatInput.value = "";
  chatInput.disabled = true;
  sendBtn.disabled = true;

  const typingRow = appendTypingIndicator();
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean, history: history.slice(-6) }),
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = await resp.json();
    typingRow.remove();

    const answer = data.answer || "Sorry, I couldn't process that right now.";
    appendMessage("assistant", answer, data.citations || []);
    history.push({ role: "user", content: clean });
    history.push({ role: "assistant", content: answer });
  } catch {
    typingRow.remove();
    appendMessage(
      "assistant",
      "I'm having trouble connecting right now. Please check your connection or ask Ali Cafe staff at the counter."
    );
  } finally {
    chatInput.disabled = false;
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendQuestion(chatInput.value);
});

quickChips.addEventListener("click", (event) => {
  const btn = event.target.closest(".chip-btn");
  if (!btn || sendBtn.disabled) return;
  const prompt = btn.getAttribute("data-prompt") || btn.textContent;
  sendQuestion(prompt);
});
