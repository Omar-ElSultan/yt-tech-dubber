// yt-tech-dubber v2 — Desktop Studio client script
// Handles Live Watch sync, yt-dlp probing, Download & Merge job queue, and Library.

(() => {
  const SETTINGS_KEY = "yt_tech_dubber_v2_settings";

  const VIDEO_FORMATS = [
    { value: "mp4", label: "MP4" },
    { value: "mkv", label: "MKV" },
    { value: "webm", label: "WEBM" },
  ];
  const AUDIO_FORMATS = [
    { value: "mp3", label: "MP3" },
    { value: "m4a", label: "M4A" },
    { value: "wav", label: "WAV" },
    { value: "opus", label: "OPUS" },
  ];

  const DEFAULT_QUALITIES = [
    { height: 2160, label: "2160p (4K)" },
    { height: 1440, label: "1440p (2K)" },
    { height: 1080, label: "1080p (Full HD)" },
    { height: 720, label: "720p (HD)" },
    { height: 480, label: "480p" },
    { height: 360, label: "360p" },
  ];

  const state = {
    activeTab: "live",
    queryPrefilled: false,
    ytReady: false,
    player: null,
    session: null,
    dubbingEnabled: true,
    dubAudio: new Audio(),
    pendingAudioCleanup: null,
    activeSegmentIndex: -1,
    playingSegmentIndex: -1,
    playGeneration: 0,
    isBufferingAudio: false,
    lastPolledTime: 0,
    pollTimer: null,
    statusTimer: null,
    jobsTimer: null,
    segmentCache: new Map(),
    exportKind: "video_dubbed",
    probedInfo: null,
    probedUrlKey: "",
    libraryFiles: [],
    libraryFilter: "all",
    selectedLibraryFile: null,
    pendingDeleteFile: null,
    pendingDeleteTimer: null,
    autoDepInstallTriggered: false,
    depsPollTimer: null,
    depsRunning: false,
    settingsInitialized: false,
    toastTimer: null,
  };

  function showToast(kind, text) {
    const el = $("app-toast");
    if (!el || !text) return;
    clearTimeout(state.toastTimer);
    el.className = `app-toast ${kind || ""}`;
    el.textContent = text;
    state.toastTimer = setTimeout(() => {
      el.classList.add("hidden");
    }, 4200);
  }

  const $ = (id) => document.getElementById(id);

  function createEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function formatVoiceLabel(v) {
    const raw = String((v && v.label) || (v && v.id) || "");
    return raw
      .replace("Gemini Studio — ", "Gemini - ")
      .replace(" (Egyptian/Arabic Male — Recommended)", " (ar-EG)")
      .replace(" (Warm Male Narrator)", " (Male)")
      .replace(" (Energetic Male Podcaster)", " (Male)")
      .replace(" (Clear Female Host)", " (Female)")
      .replace(" (Warm Female Narrator)", " (Female)");
  }

  function loadStoredSettings() {
    try {
      const raw = window.localStorage.getItem(SETTINGS_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  }

  function saveStoredSettings() {
    try {
      window.localStorage.setItem(
        SETTINGS_KEY,
        JSON.stringify({
          style: $("style-select").value,
          voice: $("voice-select").value,
          rate: $("rate-select").value,
          duckVolume: Number($("duck-slider").value),
          dubVolume: Number($("dub-vol-slider").value),
        })
      );
    } catch {
      // Ignore storage quota / privacy mode failures
    }
  }

  function applyStoredSettings(saved) {
    if (!saved || typeof saved !== "object") return;
    const setIfValid = (id, val) => {
      const el = $(id);
      if (!el || val === undefined || val === null || val === "") return;
      if ([...el.options].some((o) => o.value === String(val))) {
        el.value = String(val);
      }
    };
    setIfValid("style-select", saved.style);
    setIfValid("voice-select", saved.voice);
    setIfValid("rate-select", saved.rate);
    if (typeof saved.duckVolume === "number") {
      $("duck-slider").value = String(Math.max(0, Math.min(100, saved.duckVolume)));
    }
    if (typeof saved.dubVolume === "number") {
      $("dub-vol-slider").value = String(Math.max(0, Math.min(100, saved.dubVolume)));
    }
    applyVolumes();
  }

  function formatTime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) {
      return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
    }
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "—";
    if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${bytes} B`;
  }

  function formatDateShort(epochSec) {
    if (!epochSec) return "—";
    try {
      const d = new Date(epochSec * 1000);
      const y = d.getFullYear();
      const mo = String(d.getMonth() + 1).padStart(2, "0");
      const da = String(d.getDate()).padStart(2, "0");
      const hr = String(d.getHours()).padStart(2, "0");
      const mi = String(d.getMinutes()).padStart(2, "0");
      return `${y}-${mo}-${da} ${hr}:${mi}`;
    } catch {
      return "—";
    }
  }

  function extractUrlKey(raw) {
    const s = (raw || "").trim();
    const m = s.match(/(?:v=|youtu\.be\/|shorts\/|embed\/|live\/)([A-Za-z0-9_-]{11})/);
    return m ? m[1] : s;
  }

  function setLiveStatus(kind, text) {
    $("live-status-dot").className = `dot ${kind || ""}`;
    $("live-status-text").textContent = text;
  }

  function setDownloadFeedback(kind, text) {
    const el = $("download-feedback");
    el.className = `inline-feedback ${kind || ""}`;
    el.textContent = text || "";
  }

  function makeSvgIcon(pathDList, size = 16) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.75");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    for (const d of pathDList) {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", d);
      svg.appendChild(p);
    }
    return svg;
  }

  // ------------------------------------------------------------------
  // Navigation & Settings Drawer
  // ------------------------------------------------------------------

  function stopSyncLoop() {
    clearInterval(state.pollTimer);
    clearInterval(state.statusTimer);
    state.pollTimer = null;
    state.statusTimer = null;
  }

  function switchTab(tab) {
    const valid = ["live", "download", "library"];
    if (!valid.includes(tab)) return;
    state.activeTab = tab;

    for (const name of valid) {
      const btn = $(`tab-btn-${name}`);
      const view = $(`view-${name}`);
      const isCurrent = name === tab;
      btn.classList.toggle("active", isCurrent);
      btn.setAttribute("aria-selected", isCurrent ? "true" : "false");
      view.classList.toggle("active", isCurrent);
    }

    if (tab === "live") {
      if (state.session && state.player) startSyncLoop();
    } else {
      stopSyncLoop();
    }

    if (tab === "library") {
      loadLibrary();
    } else if (tab === "download") {
      loadJobs();
    }
  }

  const KEY_INPUT_MAP = [
    ["GEMINI_API_KEY", "key-gemini"],
    ["GEMINI_API_KEY_2", "key-gemini-2"],
    ["GEMINI_API_KEY_3", "key-gemini-3"],
  ];

  async function loadSystemKeys() {
    try {
      const res = await fetch("/api/system/keys");
      if (!res.ok) return;
      const data = await res.json();
      const keys = data.keys || {};
      const encBadge = $("keys-enc-badge");
      if (encBadge && data.encryption_backend) {
        encBadge.textContent = `مشفّر (${data.encryption_backend})`;
      }
      for (const [envName] of KEY_INPUT_MAP) {
        const badge = $(`key-status-${envName}`);
        const clearBtn = $(`key-clear-${envName}`);
        const info = keys[envName];
        const configured = Boolean(info && info.configured);
        if (badge) {
          if (configured) {
            badge.textContent = info.masked || "مُفعل";
            badge.classList.add("ok");
          } else {
            badge.textContent = "غير مُعد";
            badge.classList.remove("ok");
          }
        }
        if (clearBtn) {
          clearBtn.classList.toggle("hidden", !configured);
        }
      }
    } catch {
      // Ignore transient error
    }
  }

  async function clearSystemKey(envName) {
    const feedback = $("keys-feedback");
    if (feedback) {
      feedback.className = "inline-feedback";
      feedback.textContent = "جاري المسح...";
    }
    try {
      const res = await fetch("/api/system/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clear: [envName] }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "تعذّر مسح المفتاح.");
      if (feedback) {
        feedback.className = "inline-feedback ok";
        feedback.textContent = "تم مسح المفتاح.";
      }
      await loadSystemKeys();
      await loadHealth();
    } catch (err) {
      if (feedback) {
        feedback.className = "inline-feedback err";
        feedback.textContent = err.message || "فشل المسح.";
      }
    }
  }

  async function saveSystemKeys() {
    const values = {};
    for (const [envName, inputId] of KEY_INPUT_MAP) {
      const el = $(inputId);
      const val = el ? el.value.trim() : "";
      if (val) values[envName] = val;
    }
    const feedback = $("keys-feedback");
    if (!Object.keys(values).length) {
      feedback.className = "inline-feedback err";
      feedback.textContent = "أدخل مفتاحاً واحداً على الأقل.";
      return;
    }
    $("save-keys-btn").disabled = true;
    feedback.className = "inline-feedback";
    feedback.textContent = "جاري الحفظ...";
    try {
      const res = await fetch("/api/system/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ values }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "تعذّر حفظ المفاتيح.");
      for (const [, inputId] of KEY_INPUT_MAP) {
        const el = $(inputId);
        if (el) el.value = "";
      }
      const keyCount = Number(data.configured_key_count || 0);
      feedback.className = "inline-feedback ok";
      feedback.textContent = `تم حفظ المفاتيح (${keyCount} نشط — تبديل تلقائي).`;
      await loadSystemKeys();
      await loadHealth();
    } catch (err) {
      feedback.className = "inline-feedback err";
      feedback.textContent = err.message || "فشل الحفظ.";
    } finally {
      $("save-keys-btn").disabled = false;
    }
  }

  function stopDepsPolling() {
    if (state.depsPollTimer) {
      clearInterval(state.depsPollTimer);
      state.depsPollTimer = null;
    }
  }

  function renderDependenciesSnapshot(snap) {
    if (!snap) return;
    const tools = Array.isArray(snap.tools) ? snap.tools : [];
    const byId = {};
    for (const t of tools) byId[t.id] = t;

    const setToolDiag = (elId, tool) => {
      const el = $(elId);
      if (!el || !tool) return;
      if (tool.installed) {
        el.textContent = tool.version ? `${tool.version}` : "مثبت";
        el.style.color = "var(--status-ok)";
      } else {
        el.textContent = "غير مثبت";
        el.style.color = "var(--status-err)";
      }
    };
    setToolDiag("diag-ffmpeg", byId.ffmpeg);
    setToolDiag("diag-ffprobe", byId.ffprobe);
    setToolDiag("diag-ytdlp", byId.ytdlp);
    setToolDiag("diag-webview2", byId.webview2);

    const inst = snap.install || {};
    const running = Boolean(inst.running);
    state.depsRunning = running;

    const banner = $("deps-banner");
    const dot = $("deps-banner-dot");
    const txt = $("deps-banner-text");
    const fill = $("deps-progress-fill");
    const pct = $("deps-progress-pct");
    const actionBtn = $("deps-banner-action");
    const drawerFeedback = $("deps-drawer-feedback");

    const needsAttention = !snap.all_ready || running || inst.stage === "error";
    if (!banner) return;

    if (!needsAttention) {
      banner.classList.add("hidden");
      if (drawerFeedback) {
        drawerFeedback.className = "inline-feedback ok";
        drawerFeedback.textContent = "كل الأدوات المطلوبة مثبتة وجاهزة.";
      }
      stopDepsPolling();
      return;
    }

    banner.classList.remove("hidden");
    const percent = Math.round(Math.max(0, Math.min(1, inst.progress || 0)) * 100);
    fill.style.width = `${percent}%`;
    fill.className = `deps-progress-fill ${inst.stage || ""}`;
    pct.textContent = `${percent}%`;

    if (running) {
      dot.className = "dot warn";
      txt.textContent = inst.message || "جاري تحميل وتثبيت الأدوات المطلوبة...";
      actionBtn.textContent = "إلغاء";
    } else if (inst.stage === "error") {
      dot.className = "dot err";
      txt.textContent = inst.message || "تعذّر تثبيت بعض الأدوات المطلوبة.";
      actionBtn.textContent = "إعادة المحاولة";
      if (drawerFeedback) {
        drawerFeedback.className = "inline-feedback err";
        drawerFeedback.textContent = inst.error || "فشل تثبيت الأدوات.";
      }
    } else {
      dot.className = "dot warn";
      const missingList = (snap.missing_ids || []).join(", ");
      txt.textContent = `أدوات ناقصة مطلوبة: ${missingList}`;
      actionBtn.textContent = "تثبيت الآن";
    }
  }

  function ensureDepsPolling() {
    if (state.depsPollTimer) return;
    state.depsPollTimer = setInterval(async () => {
      try {
        const res = await fetch("/api/system/dependencies");
        if (!res.ok) return;
        const snap = await res.json();
        renderDependenciesSnapshot(snap);
        if (!snap.install || !snap.install.running) {
          stopDepsPolling();
          await loadHealth();
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 800);
  }

  async function startDependencyInstall() {
    try {
      const res = await fetch("/api/system/dependencies/install", { method: "POST" });
      if (!res.ok) return;
      const snap = await res.json();
      renderDependenciesSnapshot(snap);
      if (snap.install && snap.install.running) ensureDepsPolling();
    } catch {
      const txt = $("deps-banner-text");
      if (txt) txt.textContent = "تعذّر بدء تثبيت الأدوات.";
    }
  }

  async function checkDependencies({ autoInstall = false } = {}) {
    try {
      const res = await fetch("/api/system/dependencies");
      if (!res.ok) return;
      const snap = await res.json();
      renderDependenciesSnapshot(snap);
      if (snap.install && snap.install.running) {
        ensureDepsPolling();
        return;
      }
      if (autoInstall && !snap.all_ready && !state.autoDepInstallTriggered) {
        state.autoDepInstallTriggered = true;
        await startDependencyInstall();
      }
    } catch {
      // Ignore startup error
    }
  }

  function setDrawerOpen(open) {
    $("settings-drawer").classList.toggle("hidden", !open);
    $("drawer-backdrop").classList.toggle("hidden", !open);
    if (open) {
      loadSystemKeys();
      checkDependencies({ autoInstall: false });
    }
  }

  // ------------------------------------------------------------------
  // Health & Config Loading
  // ------------------------------------------------------------------

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      $("conn-dot").className = "dot ok";
      $("conn-label").textContent = "متصل";

      const keyCount = Number(data.configured_key_count || 0);
      $("diag-providers").textContent =
        keyCount > 0 ? `${keyCount} key(s) (Gemini)` : "غير مهيأ";
      $("diag-ffmpeg").textContent = data.ffmpeg_available ? "متوفر" : "غير متوفر";
      if ($("diag-ffprobe")) {
        $("diag-ffprobe").textContent = data.ffprobe_available ? "متوفر" : "غير متوفر";
      }
      $("diag-ytdlp").textContent = data.ytdlp_available ? "متوفر" : "غير متوفر";

      if (data.output_dir) {
        $("output-dir-input").value = data.output_dir;
      }

      const banner = $("setup-banner");
      if (banner && !state.bannerDismissed) {
        banner.classList.toggle("hidden", keyCount > 0);
      }

      const voiceSel = $("voice-select");
      if (Array.isArray(data.voices) && data.voices.length) {
        const prevVoice = state.settingsInitialized ? voiceSel.value : "";
        voiceSel.textContent = "";
        let matchedPrev = false;
        for (const v of data.voices) {
          const opt = document.createElement("option");
          opt.value = v.id;
          opt.textContent = formatVoiceLabel(v);
          if (state.settingsInitialized && prevVoice && v.id === prevVoice) {
            opt.selected = true;
            matchedPrev = true;
          } else if ((!state.settingsInitialized || !prevVoice) && v.id === data.default_voice) {
            opt.selected = true;
          }
          voiceSel.appendChild(opt);
        }
        if (state.settingsInitialized && !matchedPrev && data.default_voice) {
          if ([...voiceSel.options].some((o) => o.value === data.default_voice)) {
            voiceSel.value = data.default_voice;
          }
        }
      }
      if (!state.settingsInitialized) {
        applyStoredSettings(loadStoredSettings());
        state.settingsInitialized = true;
      }
    } catch {
      $("conn-dot").className = "dot err";
      $("conn-label").textContent = "غير متصل";
    }
  }

  function prefillFromQuery() {
    if (state.queryPrefilled) return;
    state.queryPrefilled = true;
    const params = new URLSearchParams(window.location.search);
    const prefill = params.get("v") || params.get("url");
    if (prefill && !$("url-input").value.trim()) {
      $("url-input").value = prefill.includes("http")
        ? prefill
        : `https://www.youtube.com/watch?v=${prefill}`;
    }
    const tab = params.get("tab");
    if (tab && ["live", "download", "library"].includes(tab)) {
      switchTab(tab);
    }
    if (params.get("settings") === "open") {
      setDrawerOpen(true);
    }
  }

  // ------------------------------------------------------------------
  // TAB 1: Real-Time Synced Live Watch
  // ------------------------------------------------------------------

  function applyVolumes() {
    const duckPct = Number($("duck-slider").value);
    const dubPct = Number($("dub-vol-slider").value);
    $("duck-val").textContent = `${duckPct}%`;
    $("dub-vol-val").textContent = `${dubPct}%`;
    state.dubAudio.volume = Math.max(0, Math.min(1, dubPct / 100));
    if (state.player && typeof state.player.setVolume === "function") {
      state.player.setVolume(state.dubbingEnabled ? duckPct : 100);
    }
  }

  window.onYouTubeIframeAPIReady = function () {
    state.ytReady = true;
  };

  function findSegmentIndex(timeSec) {
    if (!state.session || !state.session.segments.length) return -1;
    const segs = state.session.segments;
    for (let i = 0; i < segs.length; i++) {
      if (timeSec < segs[i].start - 0.25) return -1;
      if (timeSec < segs[i].end) return i;
    }
    return -1;
  }

  function findUpcomingSegmentIndex(timeSec) {
    if (!state.session || !state.session.segments.length) return -1;
    const segs = state.session.segments;
    for (let i = 0; i < segs.length; i++) {
      if (timeSec < segs[i].end) return i;
    }
    return segs.length - 1;
  }

  function renderSegmentList() {
    const list = $("transcript-list");
    list.textContent = "";
    if (!state.session) return;
    $("seg-counter-val").textContent = String(state.session.segments.length);

    for (const seg of state.session.segments) {
      const item = createEl("div", "seg-item");
      item.id = `seg-card-${seg.index}`;

      const metaDiv = createEl("div", "seg-meta");
      const timeBdi = createEl("bdi", "mono-val", `${formatTime(seg.start)} - ${formatTime(seg.end)}`);
      timeBdi.dir = "ltr";

      const stateWrap = createEl("span", "seg-state");
      const dot = createEl("span", "dot");
      dot.id = `seg-dot-${seg.index}`;
      const label = createEl("span", "", "انتظار");
      label.id = `seg-lbl-${seg.index}`;
      stateWrap.append(dot, label);
      metaDiv.append(timeBdi, stateWrap);

      const arDiv = createEl("div", "seg-ar");
      arDiv.id = `seg-ar-${seg.index}`;

      const enDiv = createEl("div", "seg-en", seg.text);

      item.append(metaDiv, arDiv, enDiv);
      item.addEventListener("click", () => jumpToSegment(seg.index));
      list.appendChild(item);
    }
  }

  function highlightSegment(index) {
    if (state.activeSegmentIndex === index) return;
    if (state.activeSegmentIndex >= 0) {
      const prev = $(`seg-card-${state.activeSegmentIndex}`);
      if (prev) prev.classList.remove("active");
    }
    state.activeSegmentIndex = index;
    const el = $(`seg-card-${index}`);
    if (el) {
      el.classList.add("active");
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  async function refreshStatusSnapshot() {
    if (!state.session) return;
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/status`);
      if (!res.ok) return;
      const snap = await res.json();
      $("buffer-stats-val").textContent = `${snap.ready_segments} / ${snap.total_segments}`;
      for (const item of snap.segments) {
        const dot = $(`seg-dot-${item.index}`);
        const lbl = $(`seg-lbl-${item.index}`);
        const arEl = $(`seg-ar-${item.index}`);
        if (dot) {
          dot.className =
            item.status === "ready"
              ? "dot ok"
              : item.status === "processing"
              ? "dot warn"
              : item.status === "error"
              ? "dot err"
              : "dot";
        }
        if (lbl) {
          lbl.textContent =
            item.status === "ready"
              ? "جاهز"
              : item.status === "processing"
              ? "تجهيز"
              : item.status === "error"
              ? "خطأ"
              : "انتظار";
        }
        if (arEl && item.arabic_text && !arEl.textContent) {
          arEl.textContent = item.arabic_text;
        }
      }
    } catch {
      // Transient polling error ignored; next tick retries
    }
  }

  function stopDubAudio() {
    if (typeof state.pendingAudioCleanup === "function") {
      state.pendingAudioCleanup();
      state.pendingAudioCleanup = null;
    }
    state.dubAudio.pause();
    state.dubAudio.removeAttribute("src");
    state.dubAudio.load();
    state.playingSegmentIndex = -1;
  }

  async function fetchSegmentMeta(index) {
    if (state.segmentCache.has(index)) return state.segmentCache.get(index);
    const res = await fetch(`/api/sessions/${state.session.session_id}/segments/${index}`);
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(detail || `Segment ${index} failed`);
    }
    const meta = await res.json();
    state.segmentCache.set(index, meta);
    const arEl = $(`seg-ar-${index}`);
    if (arEl && meta.arabic_text) arEl.textContent = meta.arabic_text;
    return meta;
  }

  async function triggerPrefetch(startIndex) {
    if (!state.session) return;
    try {
      await fetch(
        `/api/sessions/${state.session.session_id}/prefetch?start_index=${startIndex}&count=3`,
        { method: "POST" }
      );
    } catch {
      // Non-fatal prefetch miss
    }
  }

  async function playSegmentSynced(index, { allowPauseWhileBuffering = true } = {}) {
    if (!state.session || !state.dubbingEnabled) return;
    if (index < 0 || index >= state.session.segments.length) return;

    const gen = ++state.playGeneration;
    const seg = state.session.segments[index];
    highlightSegment(index);

    const needsFetch = !state.segmentCache.has(index);
    let pausedYtForBuffer = false;

    if (needsFetch) {
      state.isBufferingAudio = true;
      setLiveStatus("warn", `تجهيز مقطع ${index + 1}`);
      if (
        allowPauseWhileBuffering &&
        state.player &&
        state.player.getPlayerState &&
        state.player.getPlayerState() === YT.PlayerState.PLAYING
      ) {
        state.player.pauseVideo();
        pausedYtForBuffer = true;
      }
    }

    try {
      const meta = await fetchSegmentMeta(index);
      if (gen !== state.playGeneration || !state.dubbingEnabled) return;

      triggerPrefetch(index + 1);
      $("live-caption-text").classList.remove("muted");
      $("live-caption-text").textContent = meta.arabic_text || "—";

      stopDubAudio();
      state.dubAudio.src = meta.audio_url;
      state.dubAudio.playbackRate =
        state.player && state.player.getPlaybackRate ? state.player.getPlaybackRate() : 1.0;
      applyVolumes();

      const currentYtTime =
        state.player && state.player.getCurrentTime ? state.player.getCurrentTime() : seg.start;
      const offset = Math.max(0, currentYtTime - seg.start);

      await new Promise((resolve, reject) => {
        const onReady = () => {
          cleanup();
          resolve();
        };
        const onErr = () => {
          cleanup();
          reject(new Error("تعذّر تحميل الصوت"));
        };
        const cleanup = () => {
          state.dubAudio.removeEventListener("canplay", onReady);
          state.dubAudio.removeEventListener("error", onErr);
          if (state.pendingAudioCleanup === cleanup) state.pendingAudioCleanup = null;
        };
        state.pendingAudioCleanup = cleanup;
        state.dubAudio.addEventListener("canplay", onReady, { once: true });
        state.dubAudio.addEventListener("error", onErr, { once: true });
        state.dubAudio.load();
      });

      if (gen !== state.playGeneration || !state.dubbingEnabled) return;

      if (offset > 0.4 && isFinite(state.dubAudio.duration) && offset < state.dubAudio.duration - 0.5) {
        state.dubAudio.currentTime = offset;
      }

      state.isBufferingAudio = false;
      state.playingSegmentIndex = index;

      if (pausedYtForBuffer && state.player && state.player.playVideo) {
        state.player.playVideo();
      }
      const ytPlaying =
        state.player &&
        state.player.getPlayerState &&
        (state.player.getPlayerState() === YT.PlayerState.PLAYING || pausedYtForBuffer);
      if (ytPlaying) {
        await state.dubAudio.play().catch(() => {});
      }
      setLiveStatus("ok", `مقطع ${index + 1}/${state.session.segments.length}`);
    } catch (err) {
      if (gen !== state.playGeneration) return;
      state.isBufferingAudio = false;
      setLiveStatus("err", err.message || "خطأ");
    }
  }

  function jumpToSegment(index) {
    if (!state.session || !state.player) return;
    const seg = state.session.segments[index];
    if (!seg) return;
    stopDubAudio();
    state.lastPolledTime = seg.start;
    state.player.seekTo(seg.start, true);
    state.player.playVideo();
    triggerPrefetch(index);
    if (state.dubbingEnabled) playSegmentSynced(index);
  }

  function startSyncLoop() {
    stopSyncLoop();

    state.pollTimer = setInterval(() => {
      if (!state.player || !state.session || !state.player.getCurrentTime) return;
      const ytState = state.player.getPlayerState();
      const now = state.player.getCurrentTime();
      const rate = state.player.getPlaybackRate ? state.player.getPlaybackRate() : 1.0;

      if (Math.abs(state.dubAudio.playbackRate - rate) > 0.01) {
        state.dubAudio.playbackRate = rate;
      }

      if (!state.dubbingEnabled) {
        state.lastPolledTime = now;
        return;
      }

      if (ytState === YT.PlayerState.PAUSED || ytState === YT.PlayerState.ENDED) {
        if (!state.dubAudio.paused) state.dubAudio.pause();
        state.lastPolledTime = now;
        return;
      }

      if (ytState !== YT.PlayerState.PLAYING) return;

      const jumped = Math.abs(now - state.lastPolledTime) > 1.4;
      state.lastPolledTime = now;

      const targetIdx = findSegmentIndex(now);
      if (targetIdx < 0) {
        if (jumped) {
          const upcoming = findUpcomingSegmentIndex(now);
          if (upcoming >= 0) triggerPrefetch(upcoming);
        }
        return;
      }

      if (jumped) {
        triggerPrefetch(targetIdx);
        if (targetIdx !== state.playingSegmentIndex) {
          playSegmentSynced(targetIdx);
        } else if (!state.isBufferingAudio) {
          const seg = state.session.segments[targetIdx];
          const offset = Math.max(0, now - seg.start);
          if (isFinite(state.dubAudio.duration) && offset < state.dubAudio.duration - 0.3) {
            state.dubAudio.currentTime = offset;
            state.dubAudio.play().catch(() => {});
          }
        }
        return;
      }

      if (!state.isBufferingAudio && targetIdx !== state.playingSegmentIndex) {
        const stillSpeaking =
          state.playingSegmentIndex >= 0 &&
          !state.dubAudio.paused &&
          !state.dubAudio.ended &&
          isFinite(state.dubAudio.duration) &&
          state.dubAudio.duration - state.dubAudio.currentTime > 1.2;

        if (!stillSpeaking || targetIdx > state.playingSegmentIndex + 1 || targetIdx < state.playingSegmentIndex) {
          playSegmentSynced(targetIdx);
        }
      } else if (
        !state.isBufferingAudio &&
        targetIdx === state.playingSegmentIndex &&
        state.dubAudio.paused &&
        !state.dubAudio.ended
      ) {
        state.dubAudio.play().catch(() => {});
      }
    }, 200);

    state.statusTimer = setInterval(refreshStatusSnapshot, 2000);
  }

  function createOrLoadYouTubePlayer(videoId) {
    $("monitor-empty").classList.add("hidden");
    return new Promise((resolve, reject) => {
      if (state.player && typeof state.player.cueVideoById === "function") {
        state.player.cueVideoById({ videoId, startSeconds: 0 });
        applyVolumes();
        resolve();
        return;
      }

      const init = () => {
        state.player = new YT.Player("yt-player", {
          videoId,
          playerVars: {
            rel: 0,
            modestbranding: 1,
            playsinline: 1,
            origin: window.location.origin,
          },
          events: {
            onReady: () => {
              applyVolumes();
              resolve();
            },
            onStateChange: (ev) => {
              if (!state.dubbingEnabled) return;
              if (ev.data === YT.PlayerState.PAUSED) {
                state.dubAudio.pause();
              } else if (ev.data === YT.PlayerState.PLAYING && !state.isBufferingAudio) {
                const idx = findSegmentIndex(state.player.getCurrentTime());
                if (idx === state.playingSegmentIndex && !state.dubAudio.ended) {
                  state.dubAudio.play().catch(() => {});
                } else if (idx >= 0) {
                  playSegmentSynced(idx);
                }
              }
            },
          },
        });
      };

      if (state.ytReady && window.YT && YT.Player) {
        init();
        return;
      }

      const deadline = Date.now() + 10000;
      const wait = setInterval(() => {
        if (window.YT && YT.Player) {
          clearInterval(wait);
          init();
        } else if (Date.now() > deadline) {
          clearInterval(wait);
          reject(new Error("تعذّر تحميل مشغل YouTube. تحقق من الاتصال بالإنترنت."));
        }
      }, 150);
    });
  }

  async function startLiveSession() {
    const url = $("url-input").value.trim();
    if (!url) {
      setLiveStatus("err", "أدخل رابط الفيديو");
      return;
    }

    $("primary-action-btn").disabled = true;
    stopSyncLoop();
    stopDubAudio();
    state.isBufferingAudio = false;
    state.segmentCache.clear();
    state.activeSegmentIndex = -1;
    state.playGeneration++;
    setLiveStatus("warn", "سحب النص الزمني");

    try {
      const res = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          provider: "gemini",
          style: $("style-select").value,
          tts_engine: "gemini",
          voice: $("voice-select").value,
          rate: $("rate-select").value,
          start_time: 0,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "تعذّر بدء الجلسة");

      state.session = data;
      $("toggle-dub-btn").disabled = false;
      renderSegmentList();
      await createOrLoadYouTubePlayer(data.video_id);
      if (state.player && typeof state.player.pauseVideo === "function") {
        state.player.pauseVideo();
      }
      if (state.activeTab === "live") startSyncLoop();

      setLiveStatus("warn", "تجهيز المقطع الأول");
      await fetchSegmentMeta(0);
      refreshStatusSnapshot();

      if (state.dubbingEnabled && state.player) {
        state.player.seekTo(data.segments[0].start, true);
        state.player.playVideo();
        await playSegmentSynced(0, { allowPauseWhileBuffering: false });
      }
    } catch (err) {
      setLiveStatus("err", err.message || "خطأ في الجلسة");
    } finally {
      $("primary-action-btn").disabled = false;
    }
  }

  // ------------------------------------------------------------------
  // TAB 2: Probe, Download & Merge
  // ------------------------------------------------------------------

  function populateFormatSelect(kind) {
    const sel = $("format-select");
    const list = kind === "audio_dubbed" ? AUDIO_FORMATS : VIDEO_FORMATS;
    const prev = sel.value;
    sel.textContent = "";
    for (const fmt of list) {
      const opt = document.createElement("option");
      opt.value = fmt.value;
      opt.textContent = fmt.label;
      if (fmt.value === prev) opt.selected = true;
      sel.appendChild(opt);
    }
    if (!sel.value && list.length) sel.value = list[0].value;
    syncDualTrackAvailability();
  }

  function syncDualTrackAvailability() {
    const isWebm = $("format-select").value === "webm";
    const mixSel = $("mix-mode-select");
    const dualOpt = [...mixSel.options].find((o) => o.value === "dual_track");
    if (dualOpt) {
      dualOpt.disabled = isWebm;
      if (isWebm && mixSel.value === "dual_track") {
        mixSel.value = "voiceover_duck";
      }
    }
    updateDuckVisibility();
  }

  function updateDownloadFormVisibility() {
    const kind = state.exportKind;
    $("quality-field").classList.toggle("hidden", kind === "audio_dubbed");
    $("mix-row").classList.toggle("hidden", kind !== "video_dubbed");
    $("subtitle-row").classList.toggle("hidden", kind === "video_only");
    populateFormatSelect(kind);
    updateDuckVisibility();
  }

  function updateDuckVisibility() {
    const showDuck =
      state.exportKind === "video_dubbed" && $("mix-mode-select").value === "voiceover_duck";
    $("duck-export-field").classList.toggle("hidden", !showDuck);
  }

  function resetProbeCard() {
    state.probedInfo = null;
    state.probedUrlKey = "";
    $("probe-title").textContent = "افحص رابط الفيديو لعرض الجودات المتاحة";
    $("probe-channel").textContent = "لم يتم الفحص بعد";
    $("probe-duration").textContent = "00:00";
    $("probe-captions").textContent = "الترجمة الإنجليزية: غير محددة";
    $("probe-thumb").classList.add("hidden");
    $("probe-thumb").removeAttribute("src");
    $("probe-thumb-empty").classList.remove("hidden");
    renderQualities(DEFAULT_QUALITIES);
  }

  function renderQualities(qualities) {
    const sel = $("quality-select");
    const list = Array.isArray(qualities) && qualities.length ? qualities : DEFAULT_QUALITIES;
    sel.textContent = "";
    let picked = false;
    for (const q of list) {
      const opt = document.createElement("option");
      opt.value = String(q.height);
      const sizeSuffix = q.filesize_approx ? ` (~${formatBytes(q.filesize_approx)})` : "";
      opt.textContent = `${q.label}${sizeSuffix}`;
      if (q.height === 1080) {
        opt.selected = true;
        picked = true;
      }
      sel.appendChild(opt);
    }
    if (!picked && sel.options.length) {
      sel.options[0].selected = true;
    }
  }

  async function probeCurrentVideo() {
    const url = $("url-input").value.trim();
    if (!url) {
      setDownloadFeedback("err", "أدخل رابط فيديو يوتيوب أولاً.");
      return;
    }
    $("probe-btn").disabled = true;
    setDownloadFeedback("", "جاري فحص الجودات المتاحة...");
    try {
      const res = await fetch("/api/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "فشل فحص الفيديو.");

      state.probedInfo = data;
      state.probedUrlKey = extractUrlKey(url);
      $("probe-title").textContent = data.title || data.video_id;
      $("probe-channel").textContent = data.channel || "YouTube";
      $("probe-duration").textContent = formatTime(data.duration);
      $("probe-captions").textContent = data.has_english_captions
        ? "الترجمة الإنجليزية: متوفرة"
        : "الترجمة الإنجليزية: غير متوفرة (تفريغ صوتي تلقائي عبر Gemini عند التصدير)";

      const img = $("probe-thumb");
      if (data.thumbnail_url) {
        img.src = data.thumbnail_url;
        img.classList.remove("hidden");
        $("probe-thumb-empty").classList.add("hidden");
      } else {
        img.classList.add("hidden");
        img.removeAttribute("src");
        $("probe-thumb-empty").classList.remove("hidden");
      }

      renderQualities(data.qualities);
      setDownloadFeedback("ok", `تم العثور على ${(data.qualities || []).length} جودة متاحة.`);

      if (state.exportKind !== "video_only" && data.has_english_captions) {
        const preflight = await fetchJobPreflight(buildDownloadJobPayload(url));
        if (preflight && preflight.sufficient === false && preflight.message_ar) {
          setDownloadFeedback("err", preflight.message_ar);
        }
      }
    } catch (err) {
      setDownloadFeedback("err", err.message || "تعذّر فحص الفيديو.");
    } finally {
      $("probe-btn").disabled = false;
    }
  }

  function buildDownloadJobPayload(url) {
    return {
      url,
      export_kind: state.exportKind,
      quality_height: Number($("quality-select").value || 1080),
      output_format: $("format-select").value,
      audio_mix_mode: $("mix-mode-select").value,
      duck_volume_pct: Number($("export-duck-slider").value || 12),
      embed_subtitles: Boolean($("embed-srt-check").checked),
      provider: "gemini",
      style: $("style-select").value,
      tts_engine: "gemini",
      voice: $("voice-select").value,
      rate: $("rate-select").value,
    };
  }

  async function fetchJobPreflight(payload) {
    try {
      const res = await fetch("/api/jobs/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) return null;
      return await res.json();
    } catch {
      return null;
    }
  }

  async function startDownloadMergeJob() {
    const url = $("url-input").value.trim();
    if (!url) {
      setDownloadFeedback("err", "أدخل رابط فيديو يوتيوب أولاً.");
      return;
    }

    $("start-job-btn").disabled = true;
    setDownloadFeedback("", "جاري فحص الحصة وإضافة المهمة...");
    try {
      const payload = buildDownloadJobPayload(url);
      let quotaWarning = "";
      const preflight = await fetchJobPreflight(payload);
      if (preflight && preflight.sufficient === false && preflight.message_ar) {
        quotaWarning = preflight.message_ar;
        setDownloadFeedback("err", quotaWarning);
        showToast("err", quotaWarning);
      }

      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "تعذّر إنشاء المهمة.");

      if (quotaWarning) {
        setDownloadFeedback("err", quotaWarning);
      } else {
        setDownloadFeedback("ok", "تمت إضافة المهمة إلى قائمة التنفيذ.");
      }
      await loadJobs();
      ensureJobsPolling();
    } catch (err) {
      setDownloadFeedback("err", err.message || "حدث خطأ أثناء إنشاء المهمة.");
    } finally {
      $("start-job-btn").disabled = false;
    }
  }

  function renderJobs(jobs) {
    const list = $("jobs-list");
    $("jobs-counter-val").textContent = String(jobs.length);
    list.textContent = "";

    if (!jobs.length) {
      list.appendChild(createEl("div", "rail-empty", "لا توجد مهام حالياً. اختر الجودة والصيغة وابدأ التصدير."));
      return;
    }

    for (const job of jobs) {
      const card = createEl("div", "job-card");

      const head = createEl("div", "job-head");
      head.appendChild(createEl("div", "job-title", job.title || job.video_id));
      const specText =
        job.export_kind === "audio_dubbed"
          ? job.output_format.toUpperCase()
          : `${job.quality_height}p ${job.output_format.toUpperCase()}`;
      const spec = createEl("bdi", "job-spec mono-val", specText);
      spec.dir = "ltr";
      head.appendChild(spec);
      card.appendChild(head);

      const track = createEl("div", "job-progress-track");
      const fill = createEl("div", `job-progress-fill ${job.stage}`);
      fill.style.width = `${Math.max(2, Math.round((job.progress || 0) * 100))}%`;
      track.appendChild(fill);
      card.appendChild(track);

      const foot = createEl(
        "div",
        job.stage === "error" || job.stage === "paused_quota" ? "job-foot job-foot-error" : "job-foot"
      );
      const msg = createEl(
        "span",
        job.stage === "error" || job.stage === "paused_quota" ? "err-text" : "",
        job.message || job.stage
      );
      const actions = createEl("div", "job-actions");

      const active = !["done", "error", "cancelled", "paused_quota"].includes(job.stage);
      if (active) {
        const cancelBtn = createEl("button", "btn-ghost danger", "إلغاء");
        cancelBtn.type = "button";
        cancelBtn.addEventListener("click", async () => {
          try {
            const res = await fetch(`/api/jobs/${job.job_id}/cancel`, { method: "POST" });
            if (!res.ok) setDownloadFeedback("err", "تعذّر إلغاء المهمة.");
            loadJobs();
          } catch {
            setDownloadFeedback("err", "تعذّر الاتصال بالخادم لإلغاء المهمة.");
          }
        });
        actions.appendChild(cancelBtn);
      } else if (job.stage === "error" || job.stage === "cancelled" || job.stage === "paused_quota") {
        const retryBtn = createEl("button", "btn-ghost", "إعادة المحاولة");
        retryBtn.type = "button";
        retryBtn.addEventListener("click", async () => {
          retryBtn.disabled = true;
          try {
            const res = await fetch(`/api/jobs/${job.job_id}/retry`, { method: "POST" });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "تعذّرت إعادة المحاولة.");
            setDownloadFeedback("ok", "تمت إعادة جدولة المهمة من آخر مقطع محفوظ.");
            await loadJobs();
            ensureJobsPolling();
          } catch (err) {
            setDownloadFeedback("err", err.message || "تعذّرت إعادة المحاولة.");
            retryBtn.disabled = false;
          }
        });
        actions.appendChild(retryBtn);
      } else if (job.stage === "done" && job.output_filename) {
        const sizeBdi = createEl("bdi", "mono-val muted", formatBytes(job.filesize_bytes));
        sizeBdi.dir = "ltr";
        actions.appendChild(sizeBdi);

        const playBtn = createEl("button", "btn-ghost", "تشغيل");
        playBtn.type = "button";
        playBtn.addEventListener("click", async () => {
          switchTab("library");
          await loadLibrary();
          const match = state.libraryFiles.find((f) => f.filename === job.output_filename);
          if (match) previewLibraryFile(match);
        });
        actions.appendChild(playBtn);

        const revBtn = createEl("button", "btn-ghost", "فتح");
        revBtn.type = "button";
        revBtn.addEventListener("click", () => revealFile(job.output_filename));
        actions.appendChild(revBtn);
      }

      foot.append(msg, actions);
      card.appendChild(foot);
      list.appendChild(card);
    }
  }

  async function loadJobs() {
    try {
      const res = await fetch("/api/jobs");
      if (!res.ok) return;
      const data = await res.json();
      const jobs = Array.isArray(data.jobs) ? data.jobs : [];
      renderJobs(jobs);
      const hasActive = jobs.some((j) => !["done", "error", "cancelled", "paused_quota"].includes(j.stage));
      if (hasActive) {
        ensureJobsPolling();
      } else if (state.jobsTimer) {
        clearInterval(state.jobsTimer);
        state.jobsTimer = null;
      }
      if (jobs.some((j) => j.stage === "done") && state.activeTab === "library") {
        loadLibrary();
      }
    } catch {
      // Transient poll failure ignored
    }
  }

  function ensureJobsPolling() {
    if (state.jobsTimer) return;
    state.jobsTimer = setInterval(loadJobs, 1200);
  }

  // ------------------------------------------------------------------
  // TAB 3: Local Library
  // ------------------------------------------------------------------

  async function loadLibrary() {
    try {
      const res = await fetch("/api/library");
      if (!res.ok) return;
      const data = await res.json();
      state.libraryFiles = Array.isArray(data.files) ? data.files : [];
      renderLibraryTable();
    } catch {
      // Transient error ignored
    }
  }

  function renderLibraryTable() {
    const tbody = $("library-tbody");
    tbody.textContent = "";
    const filtered =
      state.libraryFilter === "all"
        ? state.libraryFiles
        : state.libraryFiles.filter((f) => f.kind === state.libraryFilter);

    if (!filtered.length) {
      const tr = document.createElement("tr");
      const td = createEl("td", "table-empty", "لا توجد ملفات مطابقة في المكتبة.");
      td.colSpan = 5;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const file of filtered) {
      const tr = document.createElement("tr");
      if (state.selectedLibraryFile === file.filename) tr.classList.add("selected");

      const nameTd = createEl("td", "file-name-cell");
      const nameBdi = createEl("bdi", "", file.filename);
      nameBdi.dir = "ltr";
      nameTd.appendChild(nameBdi);

      const extTd = document.createElement("td");
      extTd.appendChild(createEl("span", "ext-tag", file.ext));

      const sizeTd = document.createElement("td");
      const sizeBdi = createEl("bdi", "mono-val", formatBytes(file.size_bytes));
      sizeBdi.dir = "ltr";
      sizeTd.appendChild(sizeBdi);

      const dateTd = document.createElement("td");
      const dateBdi = createEl("bdi", "mono-val muted", formatDateShort(file.modified_at));
      dateBdi.dir = "ltr";
      dateTd.appendChild(dateBdi);

      const actTd = document.createElement("td");
      const rowAct = createEl("div", "row-actions");

      const playBtn = createEl("button", "icon-btn-sm");
      playBtn.type = "button";
      playBtn.title = "معاينة";
      playBtn.setAttribute("aria-label", "معاينة");
      playBtn.appendChild(makeSvgIcon(["M6 4l14 8-14 8V4Z"]));
      playBtn.addEventListener("click", () => previewLibraryFile(file));

      const revealBtn = createEl("button", "icon-btn-sm");
      revealBtn.type = "button";
      revealBtn.title = "عرض في المجلد";
      revealBtn.setAttribute("aria-label", "عرض في المجلد");
      revealBtn.appendChild(makeSvgIcon(["M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"]));
      revealBtn.addEventListener("click", () => revealFile(file.filename));

      if (state.pendingDeleteFile === file.filename) {
        const confirmBtn = createEl("button", "btn-confirm-del", "تأكيد");
        confirmBtn.type = "button";
        confirmBtn.addEventListener("click", async () => {
          clearTimeout(state.pendingDeleteTimer);
          state.pendingDeleteFile = null;
          try {
            const delRes = await fetch(`/api/library/file/${encodeURIComponent(file.filename)}`, {
              method: "DELETE",
            });
            if (delRes.ok) {
              if (state.selectedLibraryFile === file.filename) clearPreview();
              await loadLibrary();
            } else {
              renderLibraryTable();
            }
          } catch {
            renderLibraryTable();
          }
        });
        rowAct.append(playBtn, revealBtn, confirmBtn);
      } else {
        const delBtn = createEl("button", "icon-btn-sm");
        delBtn.type = "button";
        delBtn.title = "حذف";
        delBtn.setAttribute("aria-label", "حذف");
        delBtn.appendChild(makeSvgIcon(["M3 6h18", "M8 6V4h8v2", "M19 6l-1 14H6L5 6"]));
        delBtn.addEventListener("click", () => {
          clearTimeout(state.pendingDeleteTimer);
          state.pendingDeleteFile = file.filename;
          renderLibraryTable();
          state.pendingDeleteTimer = setTimeout(() => {
            state.pendingDeleteFile = null;
            renderLibraryTable();
          }, 3500);
        });
        rowAct.append(playBtn, revealBtn, delBtn);
      }

      actTd.appendChild(rowAct);
      tr.append(nameTd, extTd, sizeTd, dateTd, actTd);
      tbody.appendChild(tr);
    }
  }

  function clearPreview() {
    state.selectedLibraryFile = null;
    $("preview-close-btn").classList.add("hidden");
    const box = $("preview-content");
    box.textContent = "";
    box.appendChild(createEl("div", "rail-empty", "اختر أي فيديو أو ملف صوتي أو نص من الجدول لمعاينته مباشرة."));
    renderLibraryTable();
  }

  async function previewLibraryFile(file) {
    state.selectedLibraryFile = file.filename;
    $("preview-close-btn").classList.remove("hidden");
    renderLibraryTable();

    const box = $("preview-content");
    box.textContent = "";
    box.appendChild(createEl("div", "preview-filename", file.filename));

    if (file.kind === "video") {
      const video = document.createElement("video");
      video.className = "preview-video";
      video.controls = true;
      video.src = file.stream_url;
      box.appendChild(video);
    } else if (file.kind === "audio") {
      const audio = document.createElement("audio");
      audio.className = "preview-audio";
      audio.controls = true;
      audio.src = file.stream_url;
      box.appendChild(audio);
    } else {
      const isSrt = String(file.ext || "").toLowerCase() === "srt";
      const pre = createEl("pre", isSrt ? "preview-text-box srt-preview" : "preview-text-box", "جاري التحميل...");
      box.appendChild(pre);
      try {
        const res = await fetch(file.stream_url);
        pre.textContent = res.ok ? await res.text() : "تعذّر قراءة الملف.";
      } catch {
        pre.textContent = "تعذّر قراءة الملف.";
      }
    }

    const revBtn = createEl("button", "btn-outline", "عرض في المجلد");
    revBtn.type = "button";
    revBtn.addEventListener("click", () => revealFile(file.filename));
    box.appendChild(revBtn);
  }

  async function revealFile(filename) {
    try {
      const res = await fetch("/api/system/reveal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(filename ? { filename } : { open_folder: true }),
      });
      if (!res.ok) {
        let msg = "تعذّر فتح موقع الملف.";
        try {
          const data = await res.json();
          if (data && data.detail) msg = data.detail;
        } catch {
          // Keep default message
        }
        showToast("err", msg);
        setDownloadFeedback("err", msg);
      }
    } catch {
      const msg = "تعذّر الاتصال بالخادم لفتح المجلد.";
      showToast("err", msg);
      setDownloadFeedback("err", msg);
    }
  }

  async function pickOutputFolder() {
    $("pick-folder-btn").disabled = true;
    try {
      const res = await fetch("/api/system/pick-folder", { method: "POST" });
      const data = await res.json();
      if (data.error) {
        setDownloadFeedback("err", `تعذّر فتح نافذة اختيار المجلد: ${data.error}`);
        return;
      }
      if (data.path) {
        const upd = await fetch("/api/system/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ output_dir: data.path }),
        });
        const updData = await upd.json();
        if (upd.ok && updData.output_dir) {
          $("output-dir-input").value = updData.output_dir;
          setDownloadFeedback("ok", "تم تحديث مجلد الحفظ.");
          loadLibrary();
        } else {
          setDownloadFeedback("err", updData.detail || "المجلد غير صالح للكتابة.");
        }
      }
    } catch {
      setDownloadFeedback("err", "تعذّر فتح نافذة اختيار المجلد.");
    } finally {
      $("pick-folder-btn").disabled = false;
    }
  }

  // ------------------------------------------------------------------
  // Event Wiring
  // ------------------------------------------------------------------

  function bindEvents() {
    for (const tab of ["live", "download", "library"]) {
      $(`tab-btn-${tab}`).addEventListener("click", () => switchTab(tab));
    }

    $("primary-action-btn").addEventListener("click", () => {
      switchTab("live");
      startLiveSession();
    });

    $("url-input").addEventListener("input", () => {
      const nextKey = extractUrlKey($("url-input").value);
      if (state.probedUrlKey && nextKey !== state.probedUrlKey) {
        resetProbeCard();
      }
    });

    $("url-input").addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      if (state.activeTab === "download") probeCurrentVideo();
      else {
        switchTab("live");
        startLiveSession();
      }
    });

    $("settings-open-btn").addEventListener("click", () => setDrawerOpen(true));
    $("settings-close-btn").addEventListener("click", () => setDrawerOpen(false));
    $("drawer-backdrop").addEventListener("click", () => setDrawerOpen(false));
    $("save-keys-btn").addEventListener("click", saveSystemKeys);
    for (const [envName] of KEY_INPUT_MAP) {
      const clearBtn = $(`key-clear-${envName}`);
      if (clearBtn) {
        clearBtn.addEventListener("click", () => clearSystemKey(envName));
      }
    }
    $("setup-banner-btn").addEventListener("click", () => setDrawerOpen(true));
    $("setup-banner-dismiss").addEventListener("click", () => {
      state.bannerDismissed = true;
      $("setup-banner").classList.add("hidden");
    });
    $("deps-banner-action").addEventListener("click", async () => {
      if (state.depsRunning) {
        await fetch("/api/system/dependencies/cancel", { method: "POST" });
        await checkDependencies({ autoInstall: false });
      } else {
        await startDependencyInstall();
      }
    });
    $("check-deps-btn").addEventListener("click", () => startDependencyInstall());
    $("open-ext-folder-btn").addEventListener("click", async () => {
      try {
        const res = await fetch("/api/system/open-extension-folder", { method: "POST" });
        if (!res.ok) {
          let msg = "تعذّر فتح مجلد إضافة Chrome.";
          try {
            const data = await res.json();
            if (data && data.detail) msg = data.detail;
          } catch {
            // Keep default message
          }
          showToast("err", msg);
          if ($("deps-drawer-feedback")) {
            $("deps-drawer-feedback").className = "inline-feedback err";
            $("deps-drawer-feedback").textContent = msg;
          }
        }
      } catch {
        showToast("err", "تعذّر الاتصال بالخادم لفتح مجلد إضافة Chrome.");
      }
    });
    if ($("open-logs-folder-btn")) {
      $("open-logs-folder-btn").addEventListener("click", async () => {
        try {
          const res = await fetch("/api/system/open-logs-folder", { method: "POST" });
          if (!res.ok) {
            let msg = "تعذّر فتح مجلد سجل المشاكل واللوجز.";
            try {
              const data = await res.json();
              if (data && data.detail) msg = data.detail;
            } catch {
              // Keep default message
            }
            showToast("err", msg);
            if ($("deps-drawer-feedback")) {
              $("deps-drawer-feedback").className = "inline-feedback err";
              $("deps-drawer-feedback").textContent = msg;
            }
          }
        } catch {
          showToast("err", "تعذّر الاتصال بالخادم لفتح مجلد السجلات.");
        }
      });
    }

    if ($("view-issues-btn")) {
      $("view-issues-btn").addEventListener("click", openIssuesModal);
    }
    if ($("issues-modal-close-btn")) {
      $("issues-modal-close-btn").addEventListener("click", closeIssuesModal);
    }
    if ($("issues-modal-backdrop")) {
      $("issues-modal-backdrop").addEventListener("click", (e) => {
        if (e.target === $("issues-modal-backdrop")) closeIssuesModal();
      });
    }
    if ($("issues-refresh-btn")) {
      $("issues-refresh-btn").addEventListener("click", () => loadIssuesSummary({ refreshModal: true }));
    }
    if ($("issues-copy-report-btn")) {
      $("issues-copy-report-btn").addEventListener("click", copyImprovementReport);
    }
    if ($("issues-save-report-btn")) {
      $("issues-save-report-btn").addEventListener("click", saveImprovementReportFile);
    }
    if ($("issues-clear-btn")) {
      $("issues-clear-btn").addEventListener("click", handleClearLogsClick);
    }

    for (const id of ["style-select", "voice-select", "rate-select"]) {
      $(id).addEventListener("change", saveStoredSettings);
    }

    $("toggle-dub-btn").addEventListener("click", () => {
      state.dubbingEnabled = !state.dubbingEnabled;
      const btn = $("toggle-dub-btn");
      btn.classList.toggle("active", state.dubbingEnabled);
      $("toggle-dub-label").textContent = state.dubbingEnabled ? "الدبلجة مفعلة" : "الدبلجة متوقفة";
      applyVolumes();
      if (!state.dubbingEnabled) {
        state.playGeneration++;
        stopDubAudio();
        setLiveStatus("", "الصوت الأصلي");
      } else if (state.session && state.player) {
        const idx = findSegmentIndex(state.player.getCurrentTime());
        if (idx >= 0) playSegmentSynced(idx);
      }
    });

    $("duck-slider").addEventListener("input", () => {
      applyVolumes();
      saveStoredSettings();
    });
    $("dub-vol-slider").addEventListener("input", () => {
      applyVolumes();
      saveStoredSettings();
    });

    $("send-to-download-btn").addEventListener("click", () => {
      switchTab("download");
      if ($("url-input").value.trim()) probeCurrentVideo();
    });

    state.dubAudio.addEventListener("ended", () => {
      if (!state.dubbingEnabled || !state.session || !state.player || state.isBufferingAudio) return;
      if (state.player.getPlayerState && state.player.getPlayerState() !== YT.PlayerState.PLAYING) return;
      const now = state.player.getCurrentTime ? state.player.getCurrentTime() : 0;
      const nextIdx = findSegmentIndex(now);
      if (nextIdx >= 0 && nextIdx !== state.playingSegmentIndex) playSegmentSynced(nextIdx);
    });

    $("export-kind-group").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("export-kind-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.exportKind = btn.dataset.kind;
        updateDownloadFormVisibility();
      });
    });

    $("format-select").addEventListener("change", syncDualTrackAvailability);
    $("mix-mode-select").addEventListener("change", updateDuckVisibility);
    $("export-duck-slider").addEventListener("input", (e) => {
      $("export-duck-val").textContent = `${e.target.value}%`;
    });

    $("probe-btn").addEventListener("click", probeCurrentVideo);
    $("start-job-btn").addEventListener("click", startDownloadMergeJob);
    $("pick-folder-btn").addEventListener("click", pickOutputFolder);
    $("open-output-dir-btn").addEventListener("click", () => revealFile(null));

    $("library-filter-group").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("library-filter-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.libraryFilter = btn.dataset.filter;
        renderLibraryTable();
      });
    });

    $("lib-refresh-btn").addEventListener("click", loadLibrary);
    $("lib-open-folder-btn").addEventListener("click", () => revealFile(null));
    $("preview-close-btn").addEventListener("click", clearPreview);

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeIssuesModal();
        setDrawerOpen(false);
      }
    });
  }

  let _clientErrorCount = 0;
  let _clearLogsConfirmArmed = false;
  let _clearLogsConfirmTimer = null;

  function reportClientErrorToBackend(source, message, stack, extra = {}) {
    if (_clientErrorCount >= 10) return;
    const text = String(message || "").trim();
    if (!text || text.includes("/api/system/client-error")) return;
    _clientErrorCount += 1;
    try {
      fetch("/api/system/client-error", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source: String(source || "window").slice(0, 64),
          message: text.slice(0, 1000),
          stack: String(stack || "").slice(0, 4000),
          url: String(window.location && window.location.pathname ? window.location.pathname : "").slice(0, 500),
          line: typeof extra.line === "number" ? extra.line : null,
          col: typeof extra.col === "number" ? extra.col : null,
        }),
      }).catch(() => {});
    } catch {
      // Never recurse inside error handler
    }
  }

  function installClientErrorCapture() {
    window.addEventListener("error", (event) => {
      const msg = event.message || (event.error && event.error.message) || "Unhandled frontend error";
      const stack = event.error && event.error.stack ? event.error.stack : "";
      reportClientErrorToBackend("error", msg, stack, { line: event.lineno, col: event.colno });
    });
    window.addEventListener("unhandledrejection", (event) => {
      const reason = event.reason;
      const msg = reason instanceof Error ? reason.message : String(reason || "Unhandled promise rejection");
      const stack = reason instanceof Error ? (reason.stack || "") : "";
      reportClientErrorToBackend("promise", msg, stack);
    });
  }

  function setIssuesFeedback(kind, text) {
    const el = $("issues-modal-feedback");
    if (!el) return;
    el.className = kind ? `inline-feedback ${kind}` : "inline-feedback";
    el.textContent = text || "";
  }

  function renderIssuesList(summary) {
    const badge = $("issues-count-badge");
    const total = Number((summary && summary.total_occurrences) || 0);
    const unique = Number((summary && summary.unique_issues) || 0);
    if (badge) {
      badge.textContent = String(total);
      badge.classList.toggle("hidden", total === 0);
    }
    if ($("issues-total-count")) $("issues-total-count").textContent = String(total);
    if ($("issues-unique-count")) $("issues-unique-count").textContent = String(unique);
    if ($("issues-top-cat")) $("issues-top-cat").textContent = (summary && summary.top_category) || "—";

    const listEl = $("issues-modal-list");
    if (!listEl) return;
    listEl.textContent = "";

    const items = (summary && Array.isArray(summary.top_issues)) ? summary.top_issues : [];
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "issues-empty";
      empty.textContent = "لا توجد أخطاء أو مشاكل مسجلة حتى الآن. ممتاز!";
      listEl.appendChild(empty);
      return;
    }

    for (const item of items) {
      const card = document.createElement("article");
      card.className = "issue-card";

      const head = document.createElement("div");
      head.className = "issue-card-head";

      const freq = document.createElement("span");
      freq.className = "issue-freq";
      freq.textContent = `×${item.count || 1}`;
      head.appendChild(freq);

      const comp = document.createElement("span");
      comp.className = "issue-tag";
      comp.textContent = String(item.component || "unknown");
      head.appendChild(comp);

      const cat = document.createElement("span");
      cat.className = "issue-tag";
      cat.textContent = String(item.category || "unknown");
      head.appendChild(cat);

      const fp = document.createElement("span");
      fp.className = "issue-tag";
      fp.textContent = `#${item.fingerprint || ""}`;
      head.appendChild(fp);

      const timeEl = document.createElement("span");
      timeEl.className = "issue-time";
      timeEl.dir = "ltr";
      timeEl.textContent = String(item.last_seen || "").replace("T", " ").slice(0, 19);
      head.appendChild(timeEl);
      card.appendChild(head);

      const msg = document.createElement("div");
      msg.className = "issue-msg";
      msg.dir = "auto";
      msg.textContent = String(item.sample_message || "");
      card.appendChild(msg);

      if (item.cause_ar) {
        const cause = document.createElement("div");
        cause.className = "issue-hint";
        const lbl = document.createElement("strong");
        lbl.textContent = "السبب المحتمل: ";
        cause.appendChild(lbl);
        cause.appendChild(document.createTextNode(String(item.cause_ar)));
        card.appendChild(cause);
      }

      if (item.solution_ar) {
        const sol = document.createElement("div");
        sol.className = "issue-hint";
        const lbl = document.createElement("strong");
        lbl.textContent = "الحل المقترح: ";
        sol.appendChild(lbl);
        sol.appendChild(document.createTextNode(String(item.solution_ar)));
        card.appendChild(sol);
      }

      if (item.sample_traceback_tail) {
        const details = document.createElement("details");
        details.className = "issue-tb";
        const sum = document.createElement("summary");
        sum.textContent = "التفاصيل التقنية (Traceback)";
        const pre = document.createElement("pre");
        pre.dir = "ltr";
        pre.textContent = String(item.sample_traceback_tail);
        details.appendChild(sum);
        details.appendChild(pre);
        card.appendChild(details);
      }

      listEl.appendChild(card);
    }
  }

  async function loadIssuesSummary({ refreshModal = false } = {}) {
    try {
      const res = await fetch("/api/system/issues/summary");
      if (!res.ok) return;
      const summary = await res.json();
      renderIssuesList(summary);
      if (refreshModal) setIssuesFeedback("ok", "تم تحديث سجل المشاكل.");
    } catch {
      if (refreshModal) setIssuesFeedback("err", "تعذّر تحميل سجل المشاكل.");
    }
  }

  function openIssuesModal() {
    const backdrop = $("issues-modal-backdrop");
    if (!backdrop) return;
    backdrop.classList.remove("hidden");
    setIssuesFeedback("", "");
    loadIssuesSummary({ refreshModal: false });
  }

  function closeIssuesModal() {
    const backdrop = $("issues-modal-backdrop");
    if (!backdrop) return;
    backdrop.classList.add("hidden");
    _clearLogsConfirmArmed = false;
    if ($("issues-clear-btn")) $("issues-clear-btn").textContent = "مسح السجل";
  }

  async function copyImprovementReport() {
    try {
      const res = await fetch("/api/system/issues/report");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(data.markdown || "");
        setIssuesFeedback("ok", "تم نسخ تقرير التحسين (بدون أي مفاتيح سرية).");
        showToast("ok", "تم نسخ تقرير التحسين.");
      } else {
        setIssuesFeedback("ok", "استخدم زر «حفظ ملف Markdown» لحفظ التقرير.");
      }
    } catch {
      setIssuesFeedback("err", "تعذّر توليد أو نسخ تقرير التحسين.");
    }
  }

  async function saveImprovementReportFile() {
    try {
      const res = await fetch("/api/system/issues/report", { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setIssuesFeedback("ok", `تم حفظ التقرير في: ${data.path}`);
      showToast("ok", "تم حفظ ملف improvement_report.md في مجلد اللوجز.");
    } catch {
      setIssuesFeedback("err", "تعذّر حفظ ملف تقرير التحسين.");
    }
  }

  async function handleClearLogsClick() {
    const btn = $("issues-clear-btn");
    if (!_clearLogsConfirmArmed) {
      _clearLogsConfirmArmed = true;
      if (btn) btn.textContent = "تأكيد المسح؟";
      setIssuesFeedback("", "اضغط «تأكيد المسح؟» لمسح جميع السجلات الحالية وبدء دورة تتبع جديدة.");
      clearTimeout(_clearLogsConfirmTimer);
      _clearLogsConfirmTimer = setTimeout(() => {
        _clearLogsConfirmArmed = false;
        if (btn) btn.textContent = "مسح السجل";
      }, 4500);
      return;
    }
    _clearLogsConfirmArmed = false;
    clearTimeout(_clearLogsConfirmTimer);
    if (btn) btn.textContent = "مسح السجل";
    try {
      const res = await fetch("/api/system/logs/clear", { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await loadIssuesSummary({ refreshModal: false });
      setIssuesFeedback("ok", "تم مسح السجل بنجاح. سيتم تسجيل أي أخطاء جديدة من الصفر.");
    } catch {
      setIssuesFeedback("err", "تعذّر مسح السجل.");
    }
  }

  installClientErrorCapture();
  bindEvents();
  updateDownloadFormVisibility();
  prefillFromQuery();
  loadHealth();
  loadIssuesSummary();
  checkDependencies({ autoInstall: true });
  loadJobs();
  loadLibrary();
})();
