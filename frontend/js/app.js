import { MultiTrackPlayer } from "./player.js";
import { TabRenderer, createChordDiagramSVG } from "./tab_renderer.js";

const $ = (id) => document.getElementById(id);

const state = {
  sourceType: "file", // "file" | "url"
  selectedFile: null,
  mode: "full_mix",
  currentTaskId: null,
  result: null,
  pollTimer: null,
  activeView: "tab",
};

const player = new MultiTrackPlayer({
  videoEl: $("videoPlayer"),
  onTimeUpdate: (t) => handleTimeUpdate(t),
  onPlayStateChange: (playing) => {
    $("btnPlayPause").textContent = playing ? "⏸" : "▶";
  },
});

const tabRenderer = new TabRenderer($("tabContainer"), {
  onSeek: (t) => player.seek(t),
  onNoteClick: (note) => {
    player.seek(note.start);
    player.synth.pluckMidi(note.pitch, note.velocity, 0.75);
  },
});

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

async function fetchSystemInfo() {
  try {
    const res = await fetch("/api/system");
    const info = await res.json();
    const badge = $("gpuBadge");
    if (info.gpu?.cuda_available) {
      badge.textContent = `GPU 加速: ${info.gpu.gpu_name} (${info.gpu.vram_gb} GB)`;
      badge.classList.add("gpu-ok");
    } else {
      badge.textContent = "运行设备: CPU 模式";
    }
    if (!info.ffmpeg_ok) {
      badge.textContent += " · ⚠ 未检测到 FFmpeg";
    }
  } catch (err) {
    $("gpuBadge").textContent = "后端连接中...";
  }
}

async function refreshHistory() {
  try {
    const res = await fetch("/api/tasks");
    const tasks = await res.json();
    $("historyCount").textContent = String(tasks.length);

    const list = $("historyList");
    list.innerHTML = "";
    if (!tasks.length) {
      list.innerHTML = '<div class="muted" style="padding:16px">暂无历史扒谱记录</div>';
      return;
    }

    for (const t of tasks) {
      const item = document.createElement("div");
      item.className = "history-item";
      const meta = t.result
        ? `${t.result.bpm} BPM · Capo ${t.result.capo} · ${t.result.notes.length} 音符`
        : t.message;

      item.innerHTML = `
        <div>
          <div class="history-item-title">${escapeHtml(t.filename)}</div>
          <div class="history-item-sub">${escapeHtml(meta)}</div>
        </div>
        <button class="btn btn-ghost btn-sm btn-del" title="删除">🗑</button>
      `;

      item.addEventListener("click", (e) => {
        if (e.target.closest(".btn-del")) return;
        $("historyOverlay").classList.add("hidden");
        if (t.status === "completed" && t.result) {
          loadResultIntoWorkspace(t.result);
        } else if (t.status === "processing" || t.status === "queued") {
          showProgressPanel(t);
          startPolling(t.task_id);
        }
      });

      item.querySelector(".btn-del").addEventListener("click", async (e) => {
        e.stopPropagation();
        await fetch(`/api/tasks/${t.task_id}`, { method: "DELETE" });
        refreshHistory();
      });

      list.appendChild(item);
    }
  } catch (_) {}
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function refreshStartButtonState() {
  if (state.sourceType === "file") {
    $("btnStartTranscribe").disabled = !state.selectedFile;
  } else {
    const val = ($("urlInput").value || "").trim();
    $("btnStartTranscribe").disabled = !(val.startsWith("http://") || val.startsWith("https://"));
  }
}

function setupUploadHandlers() {
  const dropZone = $("dropZone");
  const fileInput = $("fileInput");

  // Source tabs: local file vs online URL
  $("sourceTabs").querySelectorAll(".source-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $("sourceTabs").querySelectorAll(".source-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.sourceType = tab.dataset.source;
      $("dropZone").classList.toggle("hidden", state.sourceType !== "file");
      $("urlZone").classList.toggle("hidden", state.sourceType !== "url");
      refreshStartButtonState();
    });
  });

  $("urlInput").addEventListener("input", refreshStartButtonState);
  $("urlInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !$("btnStartTranscribe").disabled) {
      startTranscription();
    }
  });

  const selectFile = (file) => {
    if (!file) return;
    state.selectedFile = file;
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    const badge = $("selectedFileBadge");
    badge.textContent = `已选择: ${file.name} (${sizeMb} MB)`;
    badge.classList.remove("hidden");
    refreshStartButtonState();
  };

  dropZone.addEventListener("click", () => fileInput.click());
  $("btnBrowse").addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files?.length) {
      selectFile(e.dataTransfer.files[0]);
    }
  });

  $("modeSegment").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("modeSegment").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
    });
  });

  $("btnStartTranscribe").addEventListener("click", startTranscription);
}

async function startTranscription() {
  $("btnStartTranscribe").disabled = true;

  try {
    let res;
    if (state.sourceType === "url") {
      const url = ($("urlInput").value || "").trim();
      if (!url) return;
      $("btnStartTranscribe").textContent = "正在提交在线链接...";
      res = await fetch("/api/transcribe-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          mode: state.mode,
          tuning: $("optTuning").value,
          capo: parseInt($("optCapo").value, 10),
          time_signature: $("optTimeSig").value,
          simplify: $("optSimplify").checked,
          download_video: $("optDownloadVideo").checked,
        }),
      });
    } else {
      if (!state.selectedFile) return;
      $("btnStartTranscribe").textContent = "正在上传文件...";
      const formData = new FormData();
      formData.append("file", state.selectedFile);
      formData.append("mode", state.mode);
      formData.append("tuning", $("optTuning").value);
      formData.append("capo", $("optCapo").value);
      formData.append("time_signature", $("optTimeSig").value);
      formData.append("simplify", $("optSimplify").checked ? "true" : "false");
      res = await fetch("/api/transcribe", { method: "POST", body: formData });
    }

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "提交失败" }));
      throw new Error(err.detail || "提交失败");
    }
    const task = await res.json();
    state.currentTaskId = task.task_id;
    $("stepDownload").classList.toggle("hidden", state.sourceType !== "url");
    showProgressPanel(task);
    startPolling(task.task_id);
    refreshHistory();
  } catch (err) {
    alert(`提交任务失败: ${err.message}`);
  } finally {
    $("btnStartTranscribe").textContent = "开始 AI 自动扒谱";
    refreshStartButtonState();
  }
}

function showProgressPanel(task) {
  player.pause();
  $("uploadSection").classList.add("hidden");
  $("workspaceSection").classList.add("hidden");
  $("progressSection").classList.remove("hidden");
  updateProgressUI(task);
}

function updateProgressUI(task) {
  $("progressTitle").textContent = `正在扒谱：${task.filename}`;
  $("progressMessage").textContent = task.message || "处理中...";
  $("progressPercent").textContent = `${task.progress}%`;
  $("progressBarFill").style.width = `${task.progress}%`;

  const order = ["download", "extract", "separate", "chords", "transcribe", "tab_solve"];
  if (task.stage === "download") {
    $("stepDownload").classList.remove("hidden");
  }
  const curIdx = order.indexOf(task.stage);
  $("stageStepper").querySelectorAll(".step").forEach((el) => {
    const idx = order.indexOf(el.dataset.stage);
    el.classList.remove("active", "done");
    if (task.stage === "done" || (curIdx >= 0 && idx < curIdx)) {
      el.classList.add("done");
    } else if (idx === curIdx) {
      el.classList.add("active");
    }
  });

  if (task.status === "failed") {
    $("progressError").textContent = `处理出错：${task.error || "未知错误"}`;
    $("progressError").classList.remove("hidden");
  } else {
    $("progressError").classList.add("hidden");
  }
}

function startPolling(taskId) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const res = await fetch(`/api/tasks/${taskId}`);
      if (!res.ok) return;
      const task = await res.json();
      updateProgressUI(task);

      if (task.status === "completed" && task.result) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        refreshHistory();
        loadResultIntoWorkspace(task.result);
      } else if (task.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
    } catch (_) {}
  }, 900);
}

function loadResultIntoWorkspace(result) {
  state.currentTaskId = result.task_id;
  state.result = result;

  $("uploadSection").classList.add("hidden");
  $("progressSection").classList.add("hidden");
  $("workspaceSection").classList.remove("hidden");

  // Header metadata
  $("songTitle").textContent = result.filename;
  $("metaBpm").textContent = `${result.bpm} BPM`;
  $("metaTimeSig").textContent = `${result.time_signature} 拍`;
  $("metaTuning").textContent = result.tuning_name;
  $("metaCapo").textContent = result.capo > 0 ? `变调夹 Capo ${result.capo}` : "不使用变调夹 (Capo 0)";
  $("metaStats").textContent = `${result.notes.length} 音符 · ${result.chords.length} 和弦段`;

  // Sync live recalculation controls
  $("liveTuning").value = result.tuning;
  $("liveCapo").value = String(result.capo);
  $("liveThreshold").value = String(result.options.confidence_threshold);
  $("threshVal").textContent = Number(result.options.confidence_threshold).toFixed(2);
  $("liveSimplify").checked = Boolean(result.options.simplify);

  // Recommended Capo pills
  const recWrap = $("capoRecs");
  recWrap.innerHTML = "";
  (result.recommended_capos || []).forEach((rec, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.capo = String(rec.capo);
    btn.className = `capo-pill ${rec.capo === result.capo ? "active" : ""}`;
    const pct = Math.round(rec.open_chord_ratio * 100);
    btn.textContent = `${idx === 0 ? "★ " : ""}Capo ${rec.capo} (${pct}%开放)`;
    btn.title = `主要指法: ${(rec.unique_shapes || []).join(", ")}`;
    btn.addEventListener("click", () => {
      $("liveCapo").value = String(rec.capo);
      runRecalculate();
    });
    recWrap.appendChild(btn);
  });

  // Video panel visibility
  if (result.is_video && result.stems?.video) {
    $("videoContainer").classList.remove("hidden");
  } else {
    $("videoContainer").classList.add("hidden");
  }

  // Load media stems into player
  player.load(result);
  $("seekSlider").max = String(result.duration || 1);
  $("seekSlider").value = "0";
  $("timeCurrent").textContent = "00:00";
  $("timeTotal").textContent = formatTime(result.duration);
  syncMixerUI(result);

  renderChordShelf(result);
  tabRenderer.render(result);
  renderChordChart(result);
  if (state.activeView === "ascii") {
    loadAsciiPreview();
  }
}

function syncMixerUI(result) {
  const hasBacking = Boolean(result.stems?.backing);
  const hasGuitar = Boolean(result.stems?.guitar && result.mode === "full_mix");

  $("chBacking").classList.toggle("disabled", !hasBacking);
  $("chGuitar").classList.toggle("disabled", !hasGuitar);

  ["original", "guitar", "backing", "synth"].forEach((stem) => {
    const st = player.stemState[stem];
    const toggle = document.querySelector(`.stem-toggle[data-stem="${stem}"]`);
    const slider = document.querySelector(`.stem-vol[data-stem="${stem}"]`);
    if (toggle) toggle.classList.toggle("active", st.enabled);
    if (slider) slider.value = String(st.volume);
  });
}

function renderChordShelf(result) {
  const shelf = $("chordShelf");
  shelf.innerHTML = "";

  const unique = new Map();
  for (const c of result.chords || []) {
    const key = result.capo > 0 ? c.shape : c.chord;
    if (!unique.has(key) && c.diagram) {
      unique.set(key, c);
    }
  }

  if (unique.size === 0) {
    shelf.innerHTML = '<div class="muted" style="font-size:13px">未识别出明显和弦（可能是纯单音 Solo）</div>';
    return;
  }

  for (const [key, c] of unique.entries()) {
    const card = document.createElement("div");
    card.className = "chord-card";
    card.dataset.chordKey = key;

    const sub = result.capo > 0 && c.shape !== c.chord ? `实音 ${c.chord}` : "标准按法";
    card.innerHTML = `
      <div class="chord-card-title">${escapeHtml(key)}</div>
      <div class="chord-card-sub">${escapeHtml(sub)}</div>
    `;
    card.appendChild(createChordDiagramSVG(c.diagram));
    card.addEventListener("click", () => {
      player.synth.strumChord(c.diagram.frets, result.tuning_midi, result.capo);
    });
    shelf.appendChild(card);
  }
}

function renderChordChart(result) {
  const grid = $("chordChartGrid");
  grid.innerHTML = "";
  const chordsByM = new Map();
  for (const c of result.chords || []) {
    if (!chordsByM.has(c.measure)) chordsByM.set(c.measure, []);
    chordsByM.get(c.measure).push(c);
  }

  for (const m of result.measures || []) {
    const box = document.createElement("div");
    box.className = "chord-measure-box";
    box.dataset.measure = String(m.number);

    const list = chordsByM.get(m.number) || [];
    const labels = list.length
      ? list.map((c) => `<span>${escapeHtml(result.capo > 0 ? c.shape : c.chord)}</span>`).join("")
      : '<span class="muted">—</span>';

    box.innerHTML = `
      <div class="chord-measure-num">第 ${m.number} 小节 · ${formatTime(m.start)}</div>
      <div class="chord-measure-names">${labels}</div>
    `;
    box.addEventListener("click", () => player.seek(m.start));
    grid.appendChild(box);
  }
}

async function loadAsciiPreview() {
  if (!state.currentTaskId) return;
  $("asciiPre").textContent = "加载 ASCII 六线谱中...";
  try {
    const res = await fetch(`/api/tasks/${state.currentTaskId}/export/ascii`);
    $("asciiPre").textContent = await res.text();
  } catch (err) {
    $("asciiPre").textContent = "加载失败";
  }
}

async function runRecalculate() {
  if (!state.currentTaskId) return;
  $("btnRecalc").disabled = true;
  $("btnRecalc").textContent = "重算中...";

  try {
    const payload = {
      tuning: $("liveTuning").value,
      capo: parseInt($("liveCapo").value, 10),
      time_signature: state.result.time_signature,
      min_note_duration_ms: state.result.options.min_note_duration_ms || 60,
      confidence_threshold: parseFloat($("liveThreshold").value),
      simplify: $("liveSimplify").checked,
    };

    const res = await fetch(`/api/tasks/${state.currentTaskId}/recalculate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error("重算失败");
    const updated = await res.json();
    state.result = updated;

    // Refresh visual views without interrupting loaded audio stems
    $("metaTuning").textContent = updated.tuning_name;
    $("metaCapo").textContent = updated.capo > 0 ? `变调夹 Capo ${updated.capo}` : "不使用变调夹 (Capo 0)";
    $("metaStats").textContent = `${updated.notes.length} 音符 · ${updated.chords.length} 和弦段`;

    document.querySelectorAll(".capo-pill").forEach((pill) => {
      pill.classList.toggle("active", Number(pill.dataset.capo) === updated.capo);
    });

    player.updateNotes(updated.notes);
    renderChordShelf(updated);
    tabRenderer.render(updated);
    renderChordChart(updated);
    if (state.activeView === "ascii") {
      loadAsciiPreview();
    }
  } catch (err) {
    alert(err.message);
  } finally {
    $("btnRecalc").disabled = false;
    $("btnRecalc").textContent = "应用重算";
  }
}

function handleTimeUpdate(t) {
  $("seekSlider").value = String(t);
  $("timeCurrent").textContent = formatTime(t);

  const activeMeasure = tabRenderer.updatePlayhead(t, $("chkAutoScroll").checked);

  // Highlight active chord in live pill and chord shelf
  const result = state.result;
  if (!result) return;

  const activeChord = (result.chords || []).find((c) => t >= c.start && t < c.end);
  const activeKey = activeChord ? (result.capo > 0 ? activeChord.shape : activeChord.chord) : null;
  $("currentChordLive").textContent = activeKey ? `当前和弦: ${activeKey}` : "当前和弦: —";

  document.querySelectorAll(".chord-card").forEach((el) => {
    el.classList.toggle("active-chord", Boolean(activeKey && el.dataset.chordKey === activeKey));
  });

  if (state.activeView === "chords") {
    document.querySelectorAll(".chord-measure-box").forEach((el) => {
      el.classList.toggle("active-measure", Number(el.dataset.measure) === activeMeasure);
    });
  }
}

function setupWorkspaceControls() {
  $("btnPlayPause").addEventListener("click", () => player.togglePlay());
  $("btnRestart").addEventListener("click", () => player.seek(0));
  $("seekSlider").addEventListener("input", (e) => player.seek(parseFloat(e.target.value)));
  $("playbackSpeed").addEventListener("change", (e) => player.setPlaybackRate(parseFloat(e.target.value)));

  // Spacebar toggles play/pause when not typing in an input
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !$("workspaceSection").classList.contains("hidden")) {
      if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(document.activeElement?.tagName)) return;
      e.preventDefault();
      player.togglePlay();
    }
  });

  // A-B Loop
  const updateLoopBadge = () => {
    const info = $("loopInfo");
    const clearBtn = $("btnLoopClear");
    if (player.loopA !== null || player.loopB !== null) {
      info.textContent = `A: ${player.loopA !== null ? formatTime(player.loopA) : "--"} → B: ${player.loopB !== null ? formatTime(player.loopB) : "--"}`;
      info.classList.remove("hidden");
      clearBtn.classList.remove("hidden");
    } else {
      info.classList.add("hidden");
      clearBtn.classList.add("hidden");
    }
  };
  $("btnLoopA").addEventListener("click", () => {
    player.loopA = player.currentTime;
    updateLoopBadge();
  });
  $("btnLoopB").addEventListener("click", () => {
    player.loopB = player.currentTime;
    updateLoopBadge();
  });
  $("btnLoopClear").addEventListener("click", () => {
    player.loopA = null;
    player.loopB = null;
    updateLoopBadge();
  });

  // Mixer toggles & sliders
  document.querySelectorAll(".stem-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const stem = btn.dataset.stem;
      const next = !player.stemState[stem].enabled;
      const vol = next && player.stemState[stem].volume < 0.05 ? 0.75 : player.stemState[stem].volume;
      player.setStem(stem, { enabled: next, volume: vol });
      btn.classList.toggle("active", next);
      const slider = document.querySelector(`.stem-vol[data-stem="${stem}"]`);
      if (slider) slider.value = String(vol);
    });
  });

  document.querySelectorAll(".stem-vol").forEach((slider) => {
    slider.addEventListener("input", () => {
      const stem = slider.dataset.stem;
      const vol = parseFloat(slider.value);
      const enabled = vol > 0.01;
      player.setStem(stem, { enabled, volume: vol });
      const btn = document.querySelector(`.stem-toggle[data-stem="${stem}"]`);
      if (btn) btn.classList.toggle("active", enabled);
    });
  });

  // Live recalculation
  $("liveThreshold").addEventListener("input", (e) => {
    $("threshVal").textContent = Number(e.target.value).toFixed(2);
  });
  $("btnRecalc").addEventListener("click", runRecalculate);
  $("liveTuning").addEventListener("change", runRecalculate);
  $("liveCapo").addEventListener("change", runRecalculate);
  $("liveSimplify").addEventListener("change", runRecalculate);

  // View tabs
  $("viewTabs").querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("viewTabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeView = btn.dataset.view;
      $("tabView").classList.toggle("hidden", state.activeView !== "tab");
      $("chordsView").classList.toggle("hidden", state.activeView !== "chords");
      $("asciiView").classList.toggle("hidden", state.activeView !== "ascii");
      if (state.activeView === "ascii") {
        loadAsciiPreview();
      }
    });
  });

  // Exports
  $("btnExportMusicXML").addEventListener("click", () => {
    if (state.currentTaskId) window.location.href = `/api/tasks/${state.currentTaskId}/export/musicxml`;
  });
  $("btnExportMidi").addEventListener("click", () => {
    if (state.currentTaskId) window.location.href = `/api/tasks/${state.currentTaskId}/export/midi`;
  });
  $("btnExportAscii").addEventListener("click", () => {
    if (state.currentTaskId) window.location.href = `/api/tasks/${state.currentTaskId}/export/ascii`;
  });
  $("btnCopyAscii").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("asciiPre").textContent || "");
    $("btnCopyAscii").textContent = "已复制 ✓";
    setTimeout(() => ($("btnCopyAscii").textContent = "复制全部 ASCII 谱"), 1500);
  });

  // Navigation & history drawer
  $("btnNewTask").addEventListener("click", () => {
    player.pause();
    $("workspaceSection").classList.add("hidden");
    $("progressSection").classList.add("hidden");
    $("uploadSection").classList.remove("hidden");
  });
  $("btnHistory").addEventListener("click", () => {
    refreshHistory();
    $("historyOverlay").classList.remove("hidden");
  });
  $("btnCloseHistory").addEventListener("click", () => $("historyOverlay").classList.add("hidden"));
  $("historyOverlay").addEventListener("click", (e) => {
    if (e.target === $("historyOverlay")) $("historyOverlay").classList.add("hidden");
  });
}

// Init
setupUploadHandlers();
setupWorkspaceControls();
fetchSystemInfo();
refreshHistory();
