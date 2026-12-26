// yt-tech-dubber Chrome Extension content script for youtube.com
// Syncs real-time Egyptian/MSA Arabic dubbing directly with YouTube's <video> player.

(() => {
  const DEFAULT_SETTINGS = {
    serverUrl: "http://127.0.0.1:8765",
    style: "egyptian",
    voice: "",
    provider: "auto",
    rate: "+5%",
    duckVolume: 12,
    dubVolume: 100,
    showSubtitles: true,
  };

  const state = {
    settings: { ...DEFAULT_SETTINGS },
    enabled: false,
    videoId: null,
    session: null,
    videoEl: null,
    savedVolume: null,
    savedMuted: null,
    dubAudio: new Audio(),
    segmentCache: new Map(), // index -> { meta, dataUrl }
    playingIndex: -1,
    playGeneration: 0,
    isBuffering: false,
    lastTime: 0,
    boundVideo: null,
  };

  function getWatchVideoId() {
    if (window.location.pathname === "/watch") {
      return new URLSearchParams(window.location.search).get("v");
    }
    const shorts = window.location.pathname.match(/^\/shorts\/([A-Za-z0-9_-]{11})/);
    return shorts ? shorts[1] : null;
  }

  function sendMsg(msg) {
    return new Promise((resolve) => {
      chrome.runtime.sendMessage(msg, (resp) => {
        if (chrome.runtime.lastError) {
          resolve({ ok: false, error: chrome.runtime.lastError.message });
          return;
        }
        resolve(resp || { ok: false, error: "No response from background worker" });
      });
    });
  }

  async function loadSettings() {
    const stored = await chrome.storage.local.get(DEFAULT_SETTINGS);
    state.settings = { ...DEFAULT_SETTINGS, ...stored };
    syncPanelInputs();
  }

  async function saveSettings(patch) {
    state.settings = { ...state.settings, ...patch };
    await chrome.storage.local.set(patch);
  }

  function ensureCaptionElement() {
    let cap = document.getElementById("ytd-live-caption");
    const playerContainer = document.getElementById("movie_player");
    if (!playerContainer) return null;
    if (!cap) {
      cap = document.createElement("div");
      cap.id = "ytd-live-caption";
      playerContainer.appendChild(cap);
    } else if (cap.parentElement !== playerContainer) {
      playerContainer.appendChild(cap);
    }
    return cap;
  }

  function setCaption(text) {
    const cap = ensureCaptionElement();
    if (!cap) return;
    if (state.enabled && state.settings.showSubtitles && text) {
      cap.textContent = text;
      cap.classList.add("visible");
    } else {
      cap.textContent = "";
      cap.classList.remove("visible");
    }
  }

  const MIC_SVG =
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3Z"/>' +
    '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/></svg>';

  const GEAR_SVG =
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="3"/>' +
    '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/></svg>';

  function setToggleLabel(btn, text) {
    const labelSpan = btn.querySelector(".ytd-toggle-text");
    if (labelSpan) labelSpan.textContent = text;
  }

  function setUiStatus(mode, text) {
    const btn = document.getElementById("ytd-live-toggle");
    const status = document.getElementById("ytd-live-status");
    if (btn) {
      btn.classList.remove("active", "buffering");
      if (mode === "active") {
        btn.classList.add("active");
        setToggleLabel(btn, "إيقاف الدبلجة");
      } else if (mode === "buffering") {
        btn.classList.add("buffering");
        setToggleLabel(btn, "جاري التجهيز");
      } else {
        setToggleLabel(btn, state.settings.style === "msa" ? "دبلجة فصحى" : "دبلجة مصرية");
      }
    }
    if (status) {
      status.textContent = text || "";
      status.title = text || "";
    }
  }

  function syncPanelInputs() {
    const styleEl = document.getElementById("ytd-style-select");
    const duckEl = document.getElementById("ytd-duck-range");
    const duckVal = document.getElementById("ytd-duck-label");
    const subEl = document.getElementById("ytd-sub-check");
    const openLink = document.getElementById("ytd-open-local-player");
    const dlLink = document.getElementById("ytd-open-download-studio");
    if (styleEl) styleEl.value = state.settings.style;
    if (duckEl) duckEl.value = String(state.settings.duckVolume);
    if (duckVal) duckVal.textContent = `${state.settings.duckVolume}%`;
    if (subEl) subEl.checked = Boolean(state.settings.showSubtitles);
    const vid = getWatchVideoId();
    const base = (state.settings.serverUrl || DEFAULT_SETTINGS.serverUrl).replace(/\/+$/, "");
    if (openLink) {
      openLink.href = vid ? `${base}/?v=${encodeURIComponent(vid)}` : base;
    }
    const idleLabel = state.settings.style === "msa" ? "دبلجة فصحى" : "دبلجة مصرية";
    const toggleBtn = document.getElementById("ytd-live-toggle");
    if (toggleBtn && !state.enabled) {
      setToggleLabel(toggleBtn, idleLabel);
    }
    if (dlLink) {
      dlLink.href = vid ? `${base}/?v=${encodeURIComponent(vid)}&tab=download` : `${base}/?tab=download`;
    }
  }

  function ensureDock() {
    const vid = getWatchVideoId();
    let dock = document.getElementById("ytd-live-dock");

    if (!vid) {
      if (dock) dock.style.display = "none";
      return;
    }

    if (!dock) {
      dock = document.createElement("div");
      dock.id = "ytd-live-dock";
      dock.innerHTML = `
        <div id="ytd-live-panel">
          <div class="ytd-field">
            <label>الأسلوب العربي</label>
            <select id="ytd-style-select">
              <option value="egyptian">عامية مصرية تقنية</option>
              <option value="msa">فصحى بسيطة</option>
            </select>
          </div>
          <div class="ytd-field">
            <label>صوت يوتيوب الأصلي: <bdi dir="ltr" class="ytd-mono" id="ytd-duck-label">12%</bdi></label>
            <input id="ytd-duck-range" type="range" min="0" max="100" value="12" />
          </div>
          <label class="ytd-check-row">
            <input id="ytd-sub-check" type="checkbox" checked />
            <span>إظهار النص العربي فوق الفيديو</span>
          </label>
          <a id="ytd-open-local-player" class="ytd-link-btn" href="http://127.0.0.1:8765" target="_blank" rel="noopener">
            فتح في المشغل المحلي
          </a>
          <a id="ytd-open-download-studio" class="ytd-link-btn" href="http://127.0.0.1:8765/?tab=download" target="_blank" rel="noopener">
            تحميل ودمج بجودات متعددة
          </a>
        </div>
        <div id="ytd-live-row">
          <button id="ytd-live-toggle" type="button">${MIC_SVG}<span class="ytd-toggle-text">دبلجة مصرية</span></button>
          <button id="ytd-live-gear" type="button" title="إعدادات الدبلجة" aria-label="إعدادات الدبلجة">${GEAR_SVG}</button>
          <span id="ytd-live-status"></span>
        </div>
      `;
      document.body.appendChild(dock);

      document.getElementById("ytd-live-toggle").addEventListener("click", () => {
        if (state.enabled) {
          stopDubbing();
        } else {
          startDubbing();
        }
      });

      document.getElementById("ytd-live-gear").addEventListener("click", () => {
        document.getElementById("ytd-live-panel").classList.toggle("open");
      });

      document.getElementById("ytd-style-select").addEventListener("change", async (e) => {
        await saveSettings({ style: e.target.value });
        if (state.enabled) {
          stopDubbing();
          startDubbing();
        }
      });

      document.getElementById("ytd-duck-range").addEventListener("input", async (e) => {
        const val = Number(e.target.value);
        await saveSettings({ duckVolume: val });
        document.getElementById("ytd-duck-label").textContent = `${val}%`;
        if (state.enabled && state.videoEl) {
          state.videoEl.volume = Math.max(0, Math.min(1, val / 100));
        }
      });

      document.getElementById("ytd-sub-check").addEventListener("change", async (e) => {
        await saveSettings({ showSubtitles: e.target.checked });
        if (!e.target.checked) setCaption("");
      });
    }

    dock.style.display = "flex";
    syncPanelInputs();
  }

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

  function applyDucking(enable) {
    const video = state.videoEl;
    if (!video) return;
    if (enable) {
      if (state.savedVolume === null) {
        state.savedVolume = video.volume;
        state.savedMuted = video.muted;
      }
      video.muted = false;
      video.volume = Math.max(0, Math.min(1, state.settings.duckVolume / 100));
    } else if (state.savedVolume !== null) {
      video.volume = state.savedVolume;
      video.muted = Boolean(state.savedMuted);
      state.savedVolume = null;
      state.savedMuted = null;
    }
  }

  function stopAudioOnly() {
    state.dubAudio.pause();
    state.dubAudio.removeAttribute("src");
    state.dubAudio.load();
    state.playingIndex = -1;
  }

  function stopDubbing(statusText = "") {
    state.enabled = false;
    state.playGeneration++;
    state.isBuffering = false;
    stopAudioOnly();
    applyDucking(false);
    setCaption("");
    setUiStatus("idle", statusText);
  }

  async function fetchSegmentBundle(index) {
    if (state.segmentCache.has(index)) {
      return state.segmentCache.get(index);
    }
    const metaResp = await sendMsg({
      type: "API_JSON",
      serverUrl: state.settings.serverUrl,
      path: `/api/sessions/${state.session.session_id}/segments/${index}`,
    });
    if (!metaResp.ok || !metaResp.data) {
      throw new Error(metaResp.error || `Segment ${index} failed`);
    }
    const audioResp = await sendMsg({
      type: "API_AUDIO",
      serverUrl: state.settings.serverUrl,
      path: metaResp.data.audio_url,
    });
    if (!audioResp.ok || !audioResp.dataUrl) {
      throw new Error(audioResp.error || "تعذّر تحميل صوت المقطع");
    }
    const bundle = { meta: metaResp.data, dataUrl: audioResp.dataUrl };
    state.segmentCache.set(index, bundle);
    return bundle;
  }

  function triggerPrefetch(startIndex) {
    if (!state.session) return;
    sendMsg({
      type: "API_JSON",
      serverUrl: state.settings.serverUrl,
      method: "POST",
      path: `/api/sessions/${state.session.session_id}/prefetch?start_index=${startIndex}&count=3`,
    });
  }

  async function playSegmentSynced(index) {
    if (!state.enabled || !state.session || !state.videoEl) return;
    if (index < 0 || index >= state.session.segments.length) return;

    const gen = ++state.playGeneration;
    const seg = state.session.segments[index];
    const cached = state.segmentCache.has(index);
    let pausedVideoForBuffer = false;

    if (!cached) {
      state.isBuffering = true;
      setUiStatus("buffering", `جاري تجهيز المقطع ${index + 1}/${state.session.total_segments}...`);
      if (!state.videoEl.paused) {
        state.videoEl.pause();
        pausedVideoForBuffer = true;
      }
    }

    try {
      const bundle = await fetchSegmentBundle(index);
      if (gen !== state.playGeneration || !state.enabled) return;

      triggerPrefetch(index + 1);
      setCaption(bundle.meta.arabic_text);

      state.dubAudio.pause();
      state.dubAudio.src = bundle.dataUrl;
      state.dubAudio.volume = Math.max(0, Math.min(1, state.settings.dubVolume / 100));
      state.dubAudio.playbackRate = state.videoEl.playbackRate || 1.0;

      await new Promise((resolve, reject) => {
        const onReady = () => {
          cleanup();
          resolve();
        };
        const onErr = () => {
          cleanup();
          reject(new Error("Audio decode failed"));
        };
        const cleanup = () => {
          state.dubAudio.removeEventListener("canplay", onReady);
          state.dubAudio.removeEventListener("error", onErr);
        };
        state.dubAudio.addEventListener("canplay", onReady, { once: true });
        state.dubAudio.addEventListener("error", onErr, { once: true });
        state.dubAudio.load();
      });

      if (gen !== state.playGeneration || !state.enabled) return;

      const offset = Math.max(0, state.videoEl.currentTime - seg.start);
      if (offset > 0.35 && isFinite(state.dubAudio.duration) && offset < state.dubAudio.duration - 0.4) {
        state.dubAudio.currentTime = offset;
      }

      state.isBuffering = false;
      state.playingIndex = index;
      applyDucking(true);

      if (pausedVideoForBuffer) {
        await state.videoEl.play().catch(() => {});
      }
      if (!state.videoEl.paused) {
        await state.dubAudio.play().catch(() => {});
      }
      setUiStatus("active", `مقطع ${index + 1}/${state.session.total_segments}`);
    } catch (err) {
      if (gen !== state.playGeneration) return;
      state.isBuffering = false;
      setUiStatus("idle", err.message || "خطأ في الدبلجة");
      if (pausedVideoForBuffer && state.videoEl) {
        state.videoEl.play().catch(() => {});
      }
    }
  }

  function bindVideoListeners(video) {
    if (!video || state.boundVideo === video) return;
    state.boundVideo = video;

    video.addEventListener("pause", () => {
      if (state.enabled && !state.isBuffering) {
        state.dubAudio.pause();
      }
    });

    video.addEventListener("play", () => {
      if (!state.enabled || !state.session || state.isBuffering) return;
      applyDucking(true);
      const idx = findSegmentIndex(video.currentTime);
      if (idx === state.playingIndex && !state.dubAudio.ended) {
        state.dubAudio.play().catch(() => {});
      } else if (idx >= 0) {
        playSegmentSynced(idx);
      }
    });

    video.addEventListener("ratechange", () => {
      state.dubAudio.playbackRate = video.playbackRate || 1.0;
    });

    video.addEventListener("ended", () => {
      if (state.enabled) {
        state.dubAudio.pause();
      }
    });

    video.addEventListener("seeked", () => {
      if (!state.enabled || !state.session) return;
      const idx = findSegmentIndex(video.currentTime);
      if (idx >= 0) {
        triggerPrefetch(idx);
        playSegmentSynced(idx);
      } else {
        stopAudioOnly();
        const upcoming = findUpcomingSegmentIndex(video.currentTime);
        if (upcoming >= 0) triggerPrefetch(upcoming);
      }
    });

    video.addEventListener("timeupdate", () => {
      if (!state.enabled || !state.session || state.isBuffering || video.paused) return;
      const now = video.currentTime;
      const jumped = Math.abs(now - state.lastTime) > 1.5;
      state.lastTime = now;

      const targetIdx = findSegmentIndex(now);
      if (targetIdx < 0) {
        if (jumped) {
          stopAudioOnly();
          const upcoming = findUpcomingSegmentIndex(now);
          if (upcoming >= 0) triggerPrefetch(upcoming);
        }
        return;
      }

      if (jumped) {
        triggerPrefetch(targetIdx);
        playSegmentSynced(targetIdx);
        return;
      }

      if (targetIdx !== state.playingIndex) {
        const stillSpeaking =
          state.playingIndex >= 0 &&
          !state.dubAudio.paused &&
          !state.dubAudio.ended &&
          isFinite(state.dubAudio.duration) &&
          state.dubAudio.duration - state.dubAudio.currentTime > 1.2;

        if (!stillSpeaking || targetIdx > state.playingIndex + 1 || targetIdx < state.playingIndex) {
          playSegmentSynced(targetIdx);
        }
      }
    });
  }

  async function extractBrowserEnglishCues(videoId) {
    try {
      const pageRes = await fetch(`https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`, {
        credentials: "include",
      });
      if (!pageRes.ok) return null;
      const html = await pageRes.text();
      const marker = '"captionTracks":';
      const pos = html.indexOf(marker);
      if (pos === -1) return null;

      const startBracket = html.indexOf("[", pos + marker.length);
      if (startBracket === -1) return null;
      let depth = 0;
      let inStr = false;
      let escaped = false;
      let endBracket = -1;
      for (let i = startBracket; i < html.length; i++) {
        const ch = html[i];
        if (inStr) {
          if (escaped) escaped = false;
          else if (ch === "\\") escaped = true;
          else if (ch === '"') inStr = false;
        } else {
          if (ch === '"') inStr = true;
          else if (ch === "[") depth++;
          else if (ch === "]") {
            depth--;
            if (depth === 0) {
              endBracket = i;
              break;
            }
          }
        }
      }
      if (endBracket === -1) return null;

      const tracks = JSON.parse(html.slice(startBracket, endBracket + 1));
      if (!Array.isArray(tracks) || !tracks.length) return null;

      const pick =
        tracks.find((t) => t.languageCode === "en" && t.kind !== "asr") ||
        tracks.find((t) => t.languageCode === "en") ||
        tracks.find((t) => typeof t.languageCode === "string" && t.languageCode.startsWith("en-"));
      if (!pick || !pick.baseUrl) return null;

      const capUrl = pick.baseUrl.includes("fmt=") ? pick.baseUrl : `${pick.baseUrl}&fmt=json3`;
      const capRes = await fetch(capUrl, { credentials: "include" });
      if (!capRes.ok) return null;
      const capJson = await capRes.json();
      const events = Array.isArray(capJson.events) ? capJson.events : [];
      const cues = [];
      for (const ev of events) {
        if (!Array.isArray(ev.segs)) continue;
        const text = ev.segs
          .map((s) => (s && s.utf8 ? s.utf8 : ""))
          .join("")
          .replace(/\s+/g, " ")
          .trim();
        if (!text) continue;
        cues.push({
          text,
          start: Math.max(0, Number(ev.tStartMs || 0) / 1000),
          duration: Math.max(0, Number(ev.dDurationMs || 0) / 1000),
        });
      }
      return cues.length ? cues : null;
    } catch {
      return null;
    }
  }

  async function startDubbing() {
    await loadSettings();
    const vid = getWatchVideoId();
    const video = document.querySelector("video.html5-main-video");
    if (!vid || !video) {
      setUiStatus("idle", "افتح فيديو يوتيوب الأول");
      return;
    }

    state.videoEl = video;
    state.videoId = vid;
    state.enabled = true;
    state.segmentCache.clear();
    state.playingIndex = -1;
    bindVideoListeners(video);

    setUiStatus("buffering", "جاري سحب الـ Transcript من المتصفح...");
    const startSec = Math.max(0, video.currentTime || 0);
    const browserCues = await extractBrowserEnglishCues(vid);
    const pageTitle = document.title.replace(/\s*-\s*YouTube\s*$/i, "").trim() || null;

    const resp = await sendMsg({
      type: "API_JSON",
      serverUrl: state.settings.serverUrl,
      method: "POST",
      path: "/api/sessions",
      body: {
        url: `https://www.youtube.com/watch?v=${vid}`,
        provider: state.settings.provider,
        style: state.settings.style,
        voice: state.settings.voice,
        rate: state.settings.rate,
        start_time: startSec,
        title: pageTitle,
        cues: browserCues,
      },
    });

    if (!resp.ok || !resp.data) {
      stopDubbing(resp.error || "فشل الاتصال بالسيرفر المحلي");
      return;
    }

    if (!state.enabled || getWatchVideoId() !== vid) return;

    state.session = resp.data;
    state.lastTime = video.currentTime;
    const idx = findSegmentIndex(video.currentTime);
    if (idx >= 0) {
      await playSegmentSynced(idx);
    } else {
      const upcoming = findUpcomingSegmentIndex(video.currentTime);
      if (upcoming >= 0) triggerPrefetch(upcoming);
      applyDucking(true);
      setUiStatus("active", "في انتظار بدء الكلام...");
    }
  }

  state.dubAudio.addEventListener("ended", () => {
    if (!state.enabled || !state.session || !state.videoEl || state.isBuffering || state.videoEl.paused) {
      return;
    }
    const nextIdx = findSegmentIndex(state.videoEl.currentTime);
    if (nextIdx >= 0 && nextIdx !== state.playingIndex) {
      playSegmentSynced(nextIdx);
    }
  });

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return;
    for (const [key, { newValue }] of Object.entries(changes)) {
      if (key in DEFAULT_SETTINGS) {
        state.settings[key] = newValue;
      }
    }
    syncPanelInputs();
    if (state.enabled && state.videoEl && "duckVolume" in changes) {
      state.videoEl.volume = Math.max(0, Math.min(1, state.settings.duckVolume / 100));
    }
    if ("showSubtitles" in changes && !state.settings.showSubtitles) {
      setCaption("");
    }
  });

  function handleNavigation() {
    const newVid = getWatchVideoId();
    if (state.videoId && newVid !== state.videoId) {
      stopDubbing("");
      state.session = null;
      state.segmentCache.clear();
      state.videoId = newVid;
    }
    ensureDock();
  }

  loadSettings().then(() => {
    ensureDock();
  });

  window.addEventListener("yt-navigate-finish", handleNavigation);
  setInterval(handleNavigation, 1500);
})();
