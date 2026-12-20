const statusBanner = document.getElementById("statusBanner");
const loginCard = document.getElementById("loginCard");
const dashboard = document.getElementById("dashboard");
const loginForm = document.getElementById("loginForm");
const passwordInput = document.getElementById("passwordInput");
const logoutBtn = document.getElementById("logoutBtn");
const uploadForm = document.getElementById("uploadForm");
const fileInput = document.getElementById("fileInput");
const categoryInput = document.getElementById("categoryInput");
const autoReindexInput = document.getElementById("autoReindexInput");
const reindexBtn = document.getElementById("reindexBtn");
const filesTableBody = document.getElementById("filesTableBody");
const indexMeta = document.getElementById("indexMeta");

function showBanner(message, isError = false) {
  statusBanner.textContent = message;
  statusBanner.className = isError ? "status-banner error" : "status-banner";
  statusBanner.hidden = false;
}

function hideBanner() {
  statusBanner.hidden = true;
}

function setAuthenticated(isAuth) {
  loginCard.hidden = isAuth;
  dashboard.hidden = !isAuth;
  logoutBtn.hidden = !isAuth;
}

async function loadFiles() {
  const resp = await fetch("/api/admin/files");
  if (resp.status === 401) {
    setAuthenticated(false);
    return;
  }
  const data = await resp.json();
  indexMeta.textContent = `Indexed chunks: ${data.chunk_count} · Last indexed: ${
    data.last_indexed_at ? new Date(data.last_indexed_at).toLocaleString() : "N/A"
  }`;

  filesTableBody.innerHTML = "";
  for (const f of data.files || []) {
    const tr = document.createElement("tr");

    const nameTd = document.createElement("td");
    nameTd.textContent = f.filename;
    const catTd = document.createElement("td");
    catTd.textContent = f.category;
    const updTd = document.createElement("td");
    updTd.textContent = f.last_updated;
    const sizeTd = document.createElement("td");
    sizeTd.textContent = `${(f.size_bytes / 1024).toFixed(1)} KB`;
    const actTd = document.createElement("td");

    const delBtn = document.createElement("button");
    delBtn.className = "btn-danger";
    delBtn.type = "button";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      if (!confirm(`Delete ${f.filename} and re-index?`)) return;
      const delResp = await fetch(`/api/admin/files/${encodeURIComponent(f.filename)}`, {
        method: "DELETE",
      });
      if (delResp.ok) {
        showBanner(`Deleted ${f.filename} and rebuilt index.`);
        await loadFiles();
      } else {
        showBanner("Failed to delete file.", true);
      }
    });

    actTd.appendChild(delBtn);
    tr.append(nameTd, catTd, updTd, sizeTd, actTd);
    filesTableBody.appendChild(tr);
  }
}

async function init() {
  const resp = await fetch("/api/admin/status");
  const data = await resp.json();
  setAuthenticated(Boolean(data.authenticated));
  if (data.authenticated) {
    await loadFiles();
  }
}

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideBanner();
  const resp = await fetch("/api/admin/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password: passwordInput.value }),
  });
  if (!resp.ok) {
    showBanner("Incorrect password. Please try again.", true);
    return;
  }
  passwordInput.value = "";
  setAuthenticated(true);
  showBanner("Signed in to Ali Cafe Staff Admin.");
  await loadFiles();
});

logoutBtn.addEventListener("click", async () => {
  await fetch("/api/admin/logout", { method: "POST" });
  setAuthenticated(false);
  showBanner("Signed out.");
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideBanner();
  const file = fileInput.files[0];
  if (!file) return;

  const form = new FormData();
  form.append("file", file);
  form.append("category", categoryInput.value.trim());
  form.append("auto_reindex", String(autoReindexInput.checked));

  const resp = await fetch("/api/admin/upload", { method: "POST", body: form });
  const data = await resp.json();
  if (!resp.ok) {
    showBanner(data.detail || "Upload failed.", true);
    return;
  }
  uploadForm.reset();
  autoReindexInput.checked = true;
  showBanner(
    data.reindexed
      ? `Uploaded ${data.uploaded} and re-indexed (${data.index.chunk_count} chunks).`
      : `Uploaded ${data.uploaded}. Click One-Click Re-Index when ready.`
  );
  await loadFiles();
});

reindexBtn.addEventListener("click", async () => {
  reindexBtn.disabled = true;
  hideBanner();
  try {
    const resp = await fetch("/api/admin/reindex", { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) throw new Error();
    showBanner(`Re-indexed successfully: ${data.chunk_count} chunks active.`);
    await loadFiles();
  } catch {
    showBanner("Re-index failed.", true);
  } finally {
    reindexBtn.disabled = false;
  }
});

init();
