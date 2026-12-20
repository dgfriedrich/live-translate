// Manifest V3 service worker for Live Football Translator (PT-PT -> EN-GB).
// Owns chrome.storage.local, manages the USER_MEDIA-only offscreen document,
// and coordinates popup UI controls with the live audio graph.

const OFFSCREEN_URL = "offscreen.html";

const DEFAULT_SETTINGS = {
  wsUrl: "ws://127.0.0.1:8765/ws/translate",
  httpBase: "http://127.0.0.1:8765",
  token: "",
  origVol: 0.75,
  enVol: 1.0,
  muted: false,
  duckDepth: 0.2,
  centerReduce: true,
  preset: "fast",
  voice: "bm_george",
  league: "por.1",
  squadText: "",
  showCaptions: false,
};

let currentState = {
  active: false,
  status: "Idle",
  tabTitle: "",
  elapsedSec: 0,
  rmsDb: -90,
  speaking: false,
  error: null,
  telemetry: null,
};

async function loadSettings() {
  const stored = await chrome.storage.local.get(Object.keys(DEFAULT_SETTINGS));
  return { ...DEFAULT_SETTINGS, ...stored };
}

function updateBadge() {
  if (currentState.active) {
    chrome.action.setBadgeText({ text: "LIVE" }).catch(() => {});
    chrome.action.setBadgeBackgroundColor({ color: "#16a34a" }).catch(() => {});
  } else if (currentState.error) {
    chrome.action.setBadgeText({ text: "ERR" }).catch(() => {});
    chrome.action.setBadgeBackgroundColor({ color: "#dc2626" }).catch(() => {});
  } else {
    chrome.action.setBadgeText({ text: "" }).catch(() => {});
  }
}

function broadcastState() {
  updateBadge();
  chrome.runtime.sendMessage({ type: "POPUP_STATE", state: currentState }).catch(() => {});
}

async function ensureOffscreenDocument() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  if (contexts.length > 0) {
    return;
  }
  // IMPORTANT: USER_MEDIA only. Including AUDIO_PLAYBACK can trigger 30 s idle teardown in Chromium.
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ["USER_MEDIA"],
    justification: "Capture tab audio for on-device Portuguese-to-English live commentary translation",
  });
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === "GET_STATE") {
    loadSettings().then((settings) => {
      sendResponse({ state: currentState, settings });
    });
    return true;
  }

  if (message.type === "SAVE_SETTINGS") {
    chrome.storage.local.set(message.settings || {}).then(() => {
      sendResponse({ ok: true });
    });
    return true;
  }

  if (message.type === "OFFSCREEN_STATUS") {
    currentState = { ...currentState, ...message.state };
    broadcastState();
    return false;
  }

  if (message.type === "OFFSCREEN_TELEMETRY") {
    currentState = { ...currentState, telemetry: message.telemetry };
    broadcastState();
    return false;
  }

  if (message.type === "UPDATE_AUDIO") {
    const audio = message.audio || {};
    chrome.storage.local.set(audio).then(() => {
      chrome.runtime.sendMessage({ type: "OFFSCREEN_AUDIO_SETTINGS", audio }).catch(() => {});
      sendResponse({ ok: true });
    });
    return true;
  }

  if (message.type === "UPDATE_ENGINE") {
    const engine = message.engine || {};
    chrome.storage.local.set(engine).then(() => {
      chrome.runtime.sendMessage({ type: "OFFSCREEN_ENGINE_SETTINGS", engine }).catch(() => {});
      sendResponse({ ok: true });
    });
    return true;
  }

  if (message.type === "START_LIVE") {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || !tab.id) {
          throw new Error("No active browser tab found");
        }
        const merged = { ...(await loadSettings()), ...(message.settings || {}) };
        await chrome.storage.local.set(merged);

        const streamId = await chrome.tabCapture.getMediaStreamId({
          targetTabId: tab.id,
        });
        await ensureOffscreenDocument();

        currentState = {
          active: true,
          status: "Connecting to local engine...",
          tabTitle: tab.title || tab.url || `Tab ${tab.id}`,
          elapsedSec: 0,
          rmsDb: -90,
          speaking: false,
          error: null,
          telemetry: null,
        };
        broadcastState();

        await chrome.runtime.sendMessage({
          type: "OFFSCREEN_START",
          streamId,
          settings: merged,
        });
        sendResponse({ ok: true, state: currentState });
      } catch (err) {
        currentState = {
          ...currentState,
          active: false,
          status: "Error",
          error: String(err && err.message ? err.message : err),
        };
        broadcastState();
        sendResponse({ ok: false, error: currentState.error, state: currentState });
      }
    })();
    return true;
  }

  if (message.type === "STOP_LIVE") {
    chrome.runtime.sendMessage({ type: "OFFSCREEN_STOP" }).catch(() => {});
    currentState = {
      ...currentState,
      active: false,
      status: "Stopped",
      speaking: false,
      error: null,
    };
    broadcastState();
    sendResponse({ ok: true, state: currentState });
    return false;
  }

  return false;
});
