const DEFAULTS = {
  serverUrl: "http://127.0.0.1:8765",
  style: "egyptian",
  voice: "",
  provider: "auto",
  rate: "+5%",
  duckVolume: 12,
  showSubtitles: true,
};

const $ = (id) => document.getElementById(id);

function showSaved() {
  $("savedNote").textContent = "تم حفظ الإعدادات ✓";
  setTimeout(() => {
    $("savedNote").textContent = "";
  }, 1500);
}

async function checkServer(serverUrl, selectedVoice) {
  const box = $("server-status");
  const resp = await new Promise((resolve) => {
    chrome.runtime.sendMessage(
      { type: "API_JSON", serverUrl, path: "/api/health" },
      (r) => resolve(r || { ok: false })
    );
  });

  if (resp.ok && resp.data) {
    const chain = (resp.data.configured_providers || []).join(" → ") || "لا يوجد";
    box.className = "status-box ok";
    box.textContent = `🟢 السيرفر متصل! Fallback: ${chain}`;

    const sel = $("voice");
    if (Array.isArray(resp.data.voices) && resp.data.voices.length) {
      sel.innerHTML = `<option value="">الافتراضي (${resp.data.default_voice})</option>`;
      for (const v of resp.data.voices) {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.label;
        if (v.id === selectedVoice) opt.selected = true;
        sel.appendChild(opt);
      }
    }
  } else {
    box.className = "status-box err";
    box.textContent = "🔴 السيرفر غير شغّال. افتح start_live_dubber.bat أو شغّل python live_server.py الأول.";
  }
}

async function init() {
  const cfg = { ...DEFAULTS, ...(await chrome.storage.local.get(DEFAULTS)) };
  $("serverUrl").value = cfg.serverUrl;
  $("style").value = cfg.style;
  $("provider").value = cfg.provider;
  $("duckVolume").value = String(cfg.duckVolume);
  $("duckVal").textContent = `${cfg.duckVolume}%`;
  $("showSubtitles").checked = Boolean(cfg.showSubtitles);
  $("openPlayerBtn").href = cfg.serverUrl;

  await checkServer(cfg.serverUrl, cfg.voice);

  const save = async () => {
    const next = {
      serverUrl: ($("serverUrl").value.trim() || DEFAULTS.serverUrl).replace(/\/+$/, ""),
      style: $("style").value,
      voice: $("voice").value,
      provider: $("provider").value,
      duckVolume: Number($("duckVolume").value),
      showSubtitles: $("showSubtitles").checked,
    };
    $("duckVal").textContent = `${next.duckVolume}%`;
    $("openPlayerBtn").href = next.serverUrl;
    await chrome.storage.local.set(next);
    showSaved();
  };

  for (const id of ["style", "voice", "provider", "showSubtitles"]) {
    $(id).addEventListener("change", save);
  }
  $("duckVolume").addEventListener("input", save);
  $("serverUrl").addEventListener("change", async () => {
    await save();
    await checkServer($("serverUrl").value.trim(), $("voice").value);
  });
}

init();
