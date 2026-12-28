const state = {
  projectId: null,
  videoDuration: 0,
  sourceFaces: { A: false, B: false },
  extraCharReady: false,
  assignments: {},
  detectedFaces: [],
  targetMode: "selected",
  activeJobId: null,
  modelsReady: false,
};

const el = {
  gpuPill: document.getElementById("gpu-pill"),
  modelPill: document.getElementById("model-pill"),
  modelBanner: document.getElementById("model-banner"),
  prepareBtn: document.getElementById("prepare-models-btn"),
  prepareWrap: document.getElementById("prepare-progress-wrap"),
  prepareProgress: document.getElementById("prepare-progress"),
  prepareLabel: document.getElementById("prepare-status-label"),
  announcer: document.getElementById("status-announcer"),

  videoDropzone: document.getElementById("video-dropzone"),
  videoInput: document.getElementById("video-input"),
  videoMeta: document.getElementById("video-meta"),
  videoFilename: document.getElementById("video-filename"),
  videoSpecs: document.getElementById("video-specs"),

  trimControls: document.getElementById("trim-controls"),
  trimStart: document.getElementById("trim-start"),
  trimEnd: document.getElementById("trim-end"),
  setInBtn: document.getElementById("set-in-btn"),
  setOutBtn: document.getElementById("set-out-btn"),
  trimDurationPill: document.getElementById("trim-duration-pill"),

  sourceVideo: document.getElementById("source-video"),
  sourceEmpty: document.getElementById("source-empty"),

  faceInputA: document.getElementById("face-input-a"),
  sourceFaceImgA: document.getElementById("source-face-img-a"),
  sourceFacePlaceholderA: document.getElementById("source-face-placeholder-a"),
  sourceFaceStatusA: document.getElementById("source-face-status-a"),

  faceInputB: document.getElementById("face-input-b"),
  sourceFaceImgB: document.getElementById("source-face-img-b"),
  sourceFacePlaceholderB: document.getElementById("source-face-placeholder-b"),
  sourceFaceStatusB: document.getElementById("source-face-status-b"),

  scanSection: document.getElementById("scan-section"),
  scanFacesBtn: document.getElementById("scan-faces-btn"),
  scanHint: document.getElementById("scan-hint"),
  detectedFacesList: document.getElementById("detected-faces-list"),

  blendAlpha: document.getElementById("blend-alpha"),
  blendAlphaOut: document.getElementById("blend-alpha-out"),
  sharpenAmount: document.getElementById("sharpen-amount"),
  sharpenAmountOut: document.getElementById("sharpen-amount-out"),

  framingRow: document.getElementById("framing-row"),
  framingMode: document.getElementById("framing-mode"),
  extraCharEnabled: document.getElementById("extra-char-enabled"),
  extraCharBody: document.getElementById("extra-char-body"),
  extraCharInput: document.getElementById("extra-char-input"),
  extraCharStatus: document.getElementById("extra-char-status"),
  extraCharFaceSlot: document.getElementById("extra-char-face-slot"),
  extraCharEnter: document.getElementById("extra-char-enter"),
  extraCharX: document.getElementById("extra-char-x"),
  extraCharXOut: document.getElementById("extra-char-x-out"),
  extraCharScale: document.getElementById("extra-char-scale"),
  extraCharScaleOut: document.getElementById("extra-char-scale-out"),
  extraCharFlip: document.getElementById("extra-char-flip"),
  extraCharTone: document.getElementById("extra-char-tone"),
  hdRestoreToggle: document.getElementById("hd-restore-toggle"),
  aiBadgeToggle: document.getElementById("ai-badge-toggle"),
  capFpsToggle: document.getElementById("cap-fps-toggle"),

  startSwapBtn: document.getElementById("start-swap-btn"),
  cancelSwapBtn: document.getElementById("cancel-swap-btn"),
  actionError: document.getElementById("action-error"),

  renderCard: document.getElementById("render-card"),
  renderStatsPill: document.getElementById("render-stats-pill"),
  renderStatusLabel: document.getElementById("render-status-label"),
  renderProgress: document.getElementById("render-progress"),
  livePreviewWrap: document.getElementById("live-preview-wrap"),
  livePreviewImg: document.getElementById("live-preview-img"),

  outputCard: document.getElementById("output-card"),
  outputVideo: document.getElementById("output-video"),
  downloadOutputLink: document.getElementById("download-output-link"),

  openTipsBtn: document.getElementById("open-tips-btn"),
  tipsDialog: document.getElementById("tips-dialog"),
};

function announce(msg) {
  el.announcer.textContent = msg;
}

function showError(msg) {
  if (!msg) {
    el.actionError.hidden = true;
    el.actionError.textContent = "";
    return;
  }
  el.actionError.textContent = msg;
  el.actionError.hidden = false;
}

function updateTrimDuration() {
  const start = Math.max(0, Number(el.trimStart.value) || 0);
  const end = Math.max(start, Number(el.trimEnd.value) || 0);
  const dur = Math.max(0, end - start);
  el.trimDurationPill.textContent = `${dur.toFixed(1)}s clip`;
}

function activeMappings() {
  return Object.entries(state.assignments)
    .filter(([, slot]) => slot === "A" || slot === "B")
    .map(([cluster_id, slot]) => ({ cluster_id, slot }));
}

function updateSwapButtonState() {
  const hasProject = Boolean(state.projectId);
  const busy = Boolean(state.activeJobId);
  const mappings = activeMappings();

  let ready = hasProject && !busy;
  if (state.targetMode === "selected") {
    ready = ready && mappings.length > 0 && mappings.every((m) => state.sourceFaces[m.slot]);
  } else if (state.targetMode !== "none") {
    ready = ready && state.sourceFaces.A;
  } else {
    ready = ready && el.extraCharEnabled.checked;
  }

  if (el.extraCharEnabled.checked) {
    const slot = el.extraCharFaceSlot.value;
    const faceOk = slot === "none" || state.sourceFaces[slot];
    ready = ready && state.extraCharReady && faceOk;
  }

  el.startSwapBtn.disabled = !ready;
  el.scanFacesBtn.disabled = !hasProject || busy;
  el.faceInputA.disabled = !hasProject || busy;
  el.faceInputB.disabled = !hasProject || busy;
  el.extraCharInput.disabled = !hasProject || busy;
}

async function refreshSystemStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    if (data.gpu_available) {
      el.gpuPill.textContent = "CUDA GPU Ready";
      el.gpuPill.className = "pill pill-success";
    } else {
      el.gpuPill.textContent = "CPU Mode";
      el.gpuPill.className = "pill pill-neutral";
    }

    state.modelsReady = Boolean(data.inswapper_ready && data.buffalo_ready);
    if (state.modelsReady) {
      el.modelPill.textContent = data.gfpgan_ready ? "AI + HD Ready" : "AI Models Ready";
      el.modelPill.className = "pill pill-success";
      el.modelBanner.hidden = true;
    } else {
      el.modelPill.textContent = "Setup Needed";
      el.modelPill.className = "pill pill-accent";
      el.modelBanner.hidden = false;
    }

    if (data.prepare?.status === "running") {
      el.prepareWrap.hidden = false;
      el.prepareBtn.disabled = true;
      el.prepareProgress.value = data.prepare.progress || 0;
      el.prepareLabel.textContent = data.prepare.message || "Preparing models...";
      setTimeout(refreshSystemStatus, 1000);
    } else if (data.prepare?.status === "error") {
      el.prepareWrap.hidden = false;
      el.prepareBtn.disabled = false;
      el.prepareLabel.textContent = data.prepare.message;
    }
  } catch {
    el.gpuPill.textContent = "Server Offline";
    el.gpuPill.className = "pill pill-danger";
  }
}

async function startModelPrepare() {
  el.prepareBtn.disabled = true;
  el.prepareWrap.hidden = false;
  el.prepareProgress.removeAttribute("value");
  el.prepareLabel.textContent = "Starting model download...";
  try {
    await fetch("/api/models/prepare", { method: "POST" });
    setTimeout(refreshSystemStatus, 800);
  } catch (err) {
    el.prepareBtn.disabled = false;
    el.prepareLabel.textContent = `Error: ${err.message}`;
  }
}

async function handleVideoUpload(file) {
  if (!file) return;
  showError("");
  el.videoMeta.hidden = false;
  el.videoFilename.textContent = file.name;
  el.videoSpecs.textContent = "Uploading & inspecting...";

  const form = new FormData();
  form.append("video", file);

  try {
    const res = await fetch("/api/projects/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    state.projectId = data.project_id;
    state.videoDuration = data.video_info.duration_sec;
    state.assignments = {};
    state.detectedFaces = [];
    state.sourceFaces = { A: false, B: false };
    state.extraCharReady = false;
    el.extraCharStatus.textContent = "Upload any Male/Female dance/acting clip or full-body photo (no green screen needed).";
    el.detectedFacesList.innerHTML = "";
    el.sourceFaceImgA.hidden = true;
    el.sourceFacePlaceholderA.hidden = false;
    el.sourceFaceStatusA.textContent = "Primary replacement face";
    el.sourceFaceImgB.hidden = true;
    el.sourceFacePlaceholderB.hidden = false;
    el.sourceFaceStatusB.textContent = "2nd person face (optional)";
    el.outputCard.hidden = true;

    el.videoSpecs.textContent = `${data.video_info.width}×${data.video_info.height} • ${data.video_info.fps}fps • ${data.video_info.duration_sec}s${data.video_info.has_audio ? " • Audio" : " • Silent"}`;
    el.sourceVideo.src = data.video_url;
    el.sourceVideo.hidden = false;
    el.sourceEmpty.hidden = true;

    el.trimControls.disabled = false;
    el.trimStart.max = String(data.video_info.duration_sec);
    el.trimEnd.max = String(data.video_info.duration_sec);
    el.trimStart.value = "0";
    el.trimEnd.value = String(data.video_info.duration_sec.toFixed(1));
    updateTrimDuration();
    updateSwapButtonState();
    announce("Video uploaded. Upload Face A (and optional Face B), then scan characters.");
  } catch (err) {
    el.videoSpecs.textContent = "";
    showError(err.message);
  }
}

async function handleSourceFaceUpload(file, slot) {
  if (!file || !state.projectId) return;
  showError("");
  const imgEl = slot === "B" ? el.sourceFaceImgB : el.sourceFaceImgA;
  const phEl = slot === "B" ? el.sourceFacePlaceholderB : el.sourceFacePlaceholderA;
  const statusEl = slot === "B" ? el.sourceFaceStatusB : el.sourceFaceStatusA;

  statusEl.textContent = `Analyzing Face ${slot}...`;
  const form = new FormData();
  form.append("face_image", file);
  form.append("slot", slot);

  try {
    const res = await fetch(`/api/projects/${state.projectId}/source-face`, {
      method: "POST",
      body: form,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Could not detect face in photo");

    state.sourceFaces[slot] = true;
    imgEl.src = data.face_url;
    imgEl.hidden = false;
    phEl.hidden = true;
    statusEl.textContent = `Face ${slot} locked (${Math.round(data.det_score * 100)}%)`;

    if (slot === "B" && state.detectedFaces.length >= 2 && !state.assignments[state.detectedFaces[1].cluster_id]) {
      state.assignments[state.detectedFaces[1].cluster_id] = "B";
      renderDetectedFaces();
    }

    await refreshSystemStatus();
    updateSwapButtonState();
    announce(`Replacement Face ${slot} ready.`);
  } catch (err) {
    state.sourceFaces[slot] = false;
    statusEl.textContent = err.message;
    updateSwapButtonState();
  }
}

function renderDetectedFaces() {
  el.detectedFacesList.innerHTML = "";
  state.detectedFaces.forEach((face, idx) => {
    const li = document.createElement("li");
    li.className = "face-tile-card";
    const assigned = state.assignments[face.cluster_id] || "";
    if (assigned) li.classList.add("is-assigned");

    const img = document.createElement("img");
    img.src = face.thumbnail_url;
    img.alt = `Character ${idx + 1}`;
    img.width = 96;
    img.height = 96;

    const meta = document.createElement("span");
    meta.className = "face-tile-meta";
    meta.textContent = `Char ${idx + 1} (${face.appearances}x)`;

    const select = document.createElement("select");
    select.className = "face-assign-select";
    select.setAttribute("aria-label", `Assign replacement face for Character ${idx + 1}`);
    [
      { value: "", label: "Skip" },
      { value: "A", label: "Use Face A" },
      { value: "B", label: "Use Face B" },
    ].forEach((opt) => {
      const option = document.createElement("option");
      option.value = opt.value;
      option.textContent = opt.label;
      if (assigned === opt.value) option.selected = true;
      select.appendChild(option);
    });

    select.addEventListener("change", (e) => {
      const val = e.target.value;
      if (val) {
        state.assignments[face.cluster_id] = val;
      } else {
        delete state.assignments[face.cluster_id];
      }
      li.classList.toggle("is-assigned", Boolean(val));
      updateSwapButtonState();
    });

    li.append(img, meta, select);
    el.detectedFacesList.appendChild(li);
  });
}

async function scanCharacters() {
  if (!state.projectId) return;
  showError("");
  el.scanFacesBtn.disabled = true;
  el.scanFacesBtn.textContent = "Scanning Clip...";
  el.detectedFacesList.innerHTML = "";

  try {
    const res = await fetch(`/api/projects/${state.projectId}/detect-faces`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_sec: Number(el.trimStart.value) || 0,
        end_sec: Number(el.trimEnd.value) || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Character scan failed");

    state.detectedFaces = data.faces || [];
    state.assignments = {};
    if (!state.detectedFaces.length) {
      el.scanHint.textContent = "No clear faces detected in this trim range. Try Largest Face mode.";
    } else {
      el.scanHint.textContent = `Found ${state.detectedFaces.length} character(s). Assign Face A / Face B (1 or 2 faces at once):`;
      state.assignments[state.detectedFaces[0].cluster_id] = "A";
      if (state.sourceFaces.B && state.detectedFaces.length >= 2) {
        state.assignments[state.detectedFaces[1].cluster_id] = "B";
      }
      renderDetectedFaces();
    }
    await refreshSystemStatus();
  } catch (err) {
    showError(err.message);
  } finally {
    el.scanFacesBtn.textContent = "Scan Characters in Clip";
    updateSwapButtonState();
  }
}

async function startSwap() {
  if (!state.projectId) return;
  showError("");

  const aspect = document.querySelector('input[name="aspect-preset"]:checked')?.value || "reels_9_16";
  const mappings = activeMappings();
  const payload = {
    start_sec: Number(el.trimStart.value) || 0,
    end_sec: Number(el.trimEnd.value) || null,
    target_mode: state.targetMode,
    target_cluster_id: mappings[0]?.cluster_id || null,
    face_mappings: state.targetMode === "selected" ? mappings : [],
    extra_character: {
      enabled: el.extraCharEnabled.checked,
      swap_slot: el.extraCharFaceSlot.value,
      x_pos: (Number(el.extraCharX.value) || 72) / 100,
      scale: (Number(el.extraCharScale.value) || 78) / 100,
      enter_sec: Math.max(0, Number(el.extraCharEnter.value) || 0),
      flip_h: el.extraCharFlip.checked,
      match_tone: el.extraCharTone.checked,
    },
    aspect_preset: aspect,
    framing_mode: el.framingMode.value,
    blend_alpha: (Number(el.blendAlpha.value) || 100) / 100,
    sharpen_amount: (Number(el.sharpenAmount.value) || 25) / 100,
    hd_restore: el.hdRestoreToggle.checked,
    ai_badge: el.aiBadgeToggle.checked,
    cap_fps_30: el.capFpsToggle.checked,
  };

  try {
    const res = await fetch(`/api/projects/${state.projectId}/swap`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Could not start swap");

    state.activeJobId = data.job_id;
    el.renderCard.hidden = false;
    el.outputCard.hidden = true;
    el.cancelSwapBtn.hidden = false;
    el.renderProgress.value = 1;
    el.renderStatusLabel.textContent = "Starting face-swap engine...";
    el.renderStatsPill.textContent = "Running";
    updateSwapButtonState();
    pollJob(data.job_id);
  } catch (err) {
    showError(err.message);
  }
}

async function pollJob(jobId) {
  if (state.activeJobId !== jobId) return;
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Job lookup failed");

    el.renderProgress.value = job.progress || 0;
    el.renderStatusLabel.textContent = job.message || "Processing...";

    if (job.stats?.fps_speed) {
      el.renderStatsPill.textContent = `${job.stats.fps_speed} fps • ETA ${job.stats.eta_sec}s`;
    }
    if (job.preview_url) {
      el.livePreviewWrap.hidden = false;
      el.livePreviewImg.src = job.preview_url;
    }

    if (job.status === "done") {
      state.activeJobId = null;
      el.cancelSwapBtn.hidden = true;
      el.renderStatsPill.textContent = "Done";
      el.outputCard.hidden = false;
      el.outputVideo.src = job.output_url;
      el.downloadOutputLink.href = `${job.output_url}?download=1`;
      el.downloadOutputLink.download = job.output_filename || "reels_swap.mp4";
      updateSwapButtonState();
      announce("Face swap export finished and ready to download.");
      return;
    }

    if (job.status === "error" || job.status === "cancelled") {
      state.activeJobId = null;
      el.cancelSwapBtn.hidden = true;
      el.renderStatsPill.textContent = job.status === "cancelled" ? "Cancelled" : "Failed";
      showError(job.error || job.message);
      updateSwapButtonState();
      return;
    }

    setTimeout(() => pollJob(jobId), 750);
  } catch (err) {
    state.activeJobId = null;
    el.cancelSwapBtn.hidden = true;
    showError(err.message);
    updateSwapButtonState();
  }
}

async function cancelJob() {
  if (!state.activeJobId) return;
  await fetch(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
}

el.prepareBtn.addEventListener("click", startModelPrepare);
el.videoInput.addEventListener("change", (e) => handleVideoUpload(e.target.files?.[0]));
el.faceInputA.addEventListener("change", (e) => handleSourceFaceUpload(e.target.files?.[0], "A"));
el.faceInputB.addEventListener("change", (e) => handleSourceFaceUpload(e.target.files?.[0], "B"));
el.extraCharEnabled.addEventListener("change", () => {
  el.extraCharBody.hidden = !el.extraCharEnabled.checked;
  updateSwapButtonState();
});
el.extraCharFaceSlot.addEventListener("change", updateSwapButtonState);
el.extraCharX.addEventListener("input", () => {
  el.extraCharXOut.textContent = `${el.extraCharX.value}%`;
});
el.extraCharScale.addEventListener("input", () => {
  el.extraCharScaleOut.textContent = `${el.extraCharScale.value}%`;
});
el.extraCharInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file || !state.projectId) return;
  showError("");
  el.extraCharStatus.textContent = "Uploading character media...";
  const form = new FormData();
  form.append("character_media", file);
  try {
    const res = await fetch(`/api/projects/${state.projectId}/extra-character`, {
      method: "POST",
      body: form,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    state.extraCharReady = true;
    el.extraCharStatus.textContent = `Ready: ${data.name} (${data.detail})`;
    updateSwapButtonState();
  } catch (err) {
    state.extraCharReady = false;
    el.extraCharStatus.textContent = err.message;
    updateSwapButtonState();
  }
});
el.scanFacesBtn.addEventListener("click", scanCharacters);
el.startSwapBtn.addEventListener("click", startSwap);
el.cancelSwapBtn.addEventListener("click", cancelJob);

el.videoDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.videoDropzone.classList.add("is-dragover");
});
el.videoDropzone.addEventListener("dragleave", () => {
  el.videoDropzone.classList.remove("is-dragover");
});
el.videoDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  el.videoDropzone.classList.remove("is-dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleVideoUpload(file);
});

el.trimStart.addEventListener("input", updateTrimDuration);
el.trimEnd.addEventListener("input", updateTrimDuration);
el.setInBtn.addEventListener("click", () => {
  el.trimStart.value = el.sourceVideo.currentTime.toFixed(1);
  if (Number(el.trimEnd.value) <= Number(el.trimStart.value)) {
    el.trimEnd.value = Math.min(state.videoDuration, Number(el.trimStart.value) + 10).toFixed(1);
  }
  updateTrimDuration();
});
el.setOutBtn.addEventListener("click", () => {
  const cur = Math.max(0.5, el.sourceVideo.currentTime);
  el.trimEnd.value = cur.toFixed(1);
  if (Number(el.trimStart.value) >= cur) {
    el.trimStart.value = Math.max(0, cur - 5).toFixed(1);
  }
  updateTrimDuration();
});

document.querySelectorAll('input[name="target-mode"]').forEach((radio) => {
  radio.addEventListener("change", (e) => {
    state.targetMode = e.target.value;
    el.scanSection.hidden = state.targetMode !== "selected";
    updateSwapButtonState();
  });
});

document.querySelectorAll('input[name="aspect-preset"]').forEach((radio) => {
  radio.addEventListener("change", (e) => {
    el.framingRow.hidden = e.target.value === "original";
  });
});

el.blendAlpha.addEventListener("input", () => {
  el.blendAlphaOut.textContent = `${el.blendAlpha.value}%`;
});
el.sharpenAmount.addEventListener("input", () => {
  el.sharpenAmountOut.textContent = `${el.sharpenAmount.value}%`;
});

el.openTipsBtn.addEventListener("click", () => el.tipsDialog.showModal());

refreshSystemStatus();
