const fileInput = document.querySelector("#lectureFile");
const uploadButton = document.querySelector("#uploadButton");
const uploadPanel = document.querySelector("#uploadPanel");
const processingPanel = document.querySelector("#processingPanel");
const processingStatus = document.querySelector("#processingStatus");
const workspace = document.querySelector("#workspace");
const transcriptPanel = document.querySelector("#transcriptPanel");
const video = document.querySelector("#lectureVideo");
const lectureName = document.querySelector("#lectureName");
const searchForm = document.querySelector("#searchForm");
const questionInput = document.querySelector("#question");
const searchStatus = document.querySelector("#searchStatus");
const resultsElement = document.querySelector("#results");
const transcriptElement = document.querySelector("#transcript");

let lectureId = null;
let pollTimer = null;

fileInput.addEventListener("change", () => {
  uploadButton.disabled = !fileInput.files.length;
});

uploadButton.addEventListener("click", uploadLecture);
searchForm.addEventListener("submit", searchLecture);
document.querySelector("#newLecture").addEventListener("click", resetApp);

async function uploadLecture() {
  const file = fileInput.files[0];
  if (!file) return;

  uploadButton.disabled = true;
  uploadPanel.classList.add("hidden");
  processingPanel.classList.remove("hidden");
  processingStatus.classList.remove("error");
  processingStatus.textContent = "Uploading...";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("/api/lectures", {
      method: "POST",
      body: formData,
    });
    if (!response.ok) throw new Error(await errorMessage(response));

    const data = await response.json();
    lectureId = data.id;
    localStorage.setItem("activeLectureId", lectureId);
    pollStatus();
  } catch (error) {
    showFatalError(error);
  }
}

async function pollStatus() {
  try {
    const response = await fetch(`/api/lectures/${lectureId}`);
    if (!response.ok) throw new Error(await errorMessage(response));
    const data = await response.json();

    processingStatus.textContent = data.progress;
    if (data.status === "processing" || data.status === "queued") {
      pollTimer = window.setTimeout(pollStatus, 1500);
      return;
    }
    if (data.status === "error") {
      throw new Error(data.error || "Lecture processing failed.");
    }

    showLecture(data);
  } catch (error) {
    showFatalError(error);
  }
}

function showLecture(data) {
  uploadPanel.classList.add("hidden");
  processingPanel.classList.add("hidden");
  workspace.classList.remove("hidden");
  transcriptPanel.classList.remove("hidden");
  lectureName.textContent = data.filename;
  video.src = `/api/lectures/${lectureId}/video`;
  renderTranscript(data.chunks);
  questionInput.focus();
}

async function searchLecture(event) {
  event.preventDefault();
  const query = questionInput.value.trim();
  if (!query || !lectureId) return;

  searchStatus.classList.remove("error");
  searchStatus.textContent = "Searching the lecture…";
  resultsElement.replaceChildren();

  try {
    const response = await fetch(`/api/lectures/${lectureId}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    if (!response.ok) throw new Error(await errorMessage(response));
    const data = await response.json();
    renderResults(data.results);
  } catch (error) {
    searchStatus.textContent = error.message;
    searchStatus.classList.add("error");
  }
}

function renderResults(results) {
  searchStatus.classList.remove("error");
  searchStatus.textContent = `${results.length} relevant moment${results.length === 1 ? "" : "s"}`;

  results.forEach((result, index) => {
    const button = document.createElement("button");
    button.className = "result";
    button.type = "button";
    const pctLabel =
      typeof result.match_percent === "number" ? ` · ${result.match_percent}% match` : "";
    button.innerHTML = `
      <span class="result-time">${index + 1} · ${formatTime(result.start)}–${formatTime(result.end)}${pctLabel}</span>
      <span class="result-text">${escapeHtml(result.text)}</span>
    `;
    button.addEventListener("click", () => jumpTo(result.start));
    resultsElement.append(button);
  });
}

function renderTranscript(chunks) {
  transcriptElement.replaceChildren();
  chunks.forEach((chunk) => {
    const row = document.createElement("div");
    row.className = "transcript-row";
    const timestamp = document.createElement("button");
    timestamp.type = "button";
    timestamp.textContent = formatTime(chunk.start);
    timestamp.addEventListener("click", () => jumpTo(chunk.start));
    const text = document.createElement("span");
    text.textContent = chunk.text;
    row.append(timestamp, text);
    transcriptElement.append(row);
  });
}

function jumpTo(seconds) {
  video.currentTime = seconds;
  video.play().catch(() => {});
  video.scrollIntoView({ behavior: "smooth", block: "center" });
}

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remaining = total % 60;
  return hours
    ? `${hours}:${String(minutes).padStart(2, "0")}:${String(remaining).padStart(2, "0")}`
    : `${minutes}:${String(remaining).padStart(2, "0")}`;
}

function escapeHtml(value) {
  const element = document.createElement("span");
  element.textContent = value;
  return element.innerHTML;
}

async function errorMessage(response) {
  try {
    const data = await response.json();
    return data.detail || response.statusText;
  } catch {
    return response.statusText;
  }
}

function showFatalError(error) {
  window.clearTimeout(pollTimer);
  processingPanel.classList.remove("hidden");
  processingStatus.textContent = error.message;
  processingStatus.classList.add("error");
}

async function resetApp() {
  window.clearTimeout(pollTimer);
  lectureId = null;
  localStorage.removeItem("activeLectureId");
  fileInput.value = "";
  uploadButton.disabled = true;
  uploadPanel.classList.remove("hidden");
  processingPanel.classList.add("hidden");
  workspace.classList.add("hidden");
  transcriptPanel.classList.add("hidden");
  video.removeAttribute("src");
  video.load();
  resultsElement.replaceChildren();
  searchStatus.textContent = "";
  questionInput.value = "";
  await renderSavedLecturesInUploadPanel();
}

async function renderSavedLecturesInUploadPanel() {
  try {
    const res = await fetch("/api/lectures");
    if (!res.ok) return;
    const data = await res.json();
    const readyLectures = (data.lectures || []).filter((l) => l.status === "ready");

    let box = document.querySelector("#savedLecturesBox");
    if (!readyLectures.length) {
      if (box) box.remove();
      return;
    }

    if (!box) {
      box = document.createElement("div");
      box.id = "savedLecturesBox";
      box.style.marginTop = "1.25rem";
      uploadPanel.appendChild(box);
    }

    box.innerHTML = `<p style="margin-bottom:0.5rem;font-weight:600;">Or open an already indexed lecture:</p>`;
    readyLectures.forEach((lec) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "result";
      btn.style.marginBottom = "0.4rem";
      btn.textContent = `▶ ${lec.filename}`;
      btn.addEventListener("click", () => {
        lectureId = lec.id;
        localStorage.setItem("activeLectureId", lectureId);
        uploadPanel.classList.add("hidden");
        processingPanel.classList.remove("hidden");
        processingStatus.textContent = "Loading saved lecture...";
        pollStatus();
      });
      box.appendChild(btn);
    });
  } catch (err) {
    console.error("Failed to list saved lectures:", err);
  }
}

async function initApp() {
  try {
    const res = await fetch("/api/lectures");
    if (!res.ok) return;
    const data = await res.json();
    const lectures = data.lectures || [];
    if (!lectures.length) return;

    const rememberedId = localStorage.getItem("activeLectureId");
    const target =
      lectures.find((l) => l.id === rememberedId) ||
      lectures.find((l) => l.status === "ready");

    if (target) {
      lectureId = target.id;
      localStorage.setItem("activeLectureId", lectureId);
      uploadPanel.classList.add("hidden");
      processingPanel.classList.remove("hidden");
      processingStatus.textContent = "Restoring saved lecture...";
      pollStatus();
    } else {
      await renderSavedLecturesInUploadPanel();
    }
  } catch (err) {
    console.error("Startup restore failed:", err);
  }
}

initApp();