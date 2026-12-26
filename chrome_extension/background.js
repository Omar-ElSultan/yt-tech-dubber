// Background service worker: proxies local FastAPI server calls so youtube.com
// never runs into Mixed Content, CSP, or Private Network Access restrictions.

const DEFAULT_SERVER_URL = "http://127.0.0.1:8765";

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

async function getServerBaseUrl(overrideUrl) {
  if (overrideUrl) return overrideUrl.replace(/\/+$/, "");
  const stored = await chrome.storage.local.get({ serverUrl: DEFAULT_SERVER_URL });
  return (stored.serverUrl || DEFAULT_SERVER_URL).replace(/\/+$/, "");
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || !message.type) return false;

  if (message.type === "API_JSON") {
    (async () => {
      try {
        const base = await getServerBaseUrl(message.serverUrl);
        const url = `${base}${message.path}`;
        const opts = {
          method: message.method || "GET",
          headers: {},
        };
        if (message.body !== undefined) {
          opts.headers["Content-Type"] = "application/json";
          opts.body = JSON.stringify(message.body);
        }
        const res = await fetch(url, opts);
        const text = await res.text();
        let data = null;
        try {
          data = text ? JSON.parse(text) : null;
        } catch {
          data = { detail: text };
        }
        sendResponse({
          ok: res.ok,
          status: res.status,
          data,
          error: res.ok ? null : (data && data.detail) || `HTTP ${res.status}`,
        });
      } catch (err) {
        sendResponse({
          ok: false,
          status: 0,
          data: null,
          error: "السيرفر المحلي غير شغّال. شغّل start_live_dubber.bat أو python live_server.py الأول.",
        });
      }
    })();
    return true;
  }

  if (message.type === "API_AUDIO") {
    (async () => {
      try {
        const base = await getServerBaseUrl(message.serverUrl);
        const url = `${base}${message.path}`;
        const res = await fetch(url);
        if (!res.ok) {
          sendResponse({ ok: false, error: `HTTP ${res.status}` });
          return;
        }
        const contentType = res.headers.get("content-type") || "audio/mpeg";
        const buf = await res.arrayBuffer();
        const b64 = arrayBufferToBase64(buf);
        sendResponse({
          ok: true,
          dataUrl: `data:${contentType};base64,${b64}`,
        });
      } catch (err) {
        sendResponse({
          ok: false,
          error: err && err.message ? err.message : "Failed to fetch segment audio",
        });
      }
    })();
    return true;
  }

  return false;
});
