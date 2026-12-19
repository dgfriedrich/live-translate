// Service worker managing offscreen document lifecycle, tabCapture streamId,
// and chrome.storage (offscreen documents only have access to chrome.runtime).

const OFFSCREEN_URL = "offscreen.html";

let currentState = {
  recording: false,
  status: "Idle",
  elapsedSec: 0,
  rmsDb: -90,
  bytesSent: 0,
  error: null,
};

async function ensureOffscreenDocument() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  if (contexts.length > 0) {
    return;
  }
  // IMPORTANT: Use USER_MEDIA only. Adding AUDIO_PLAYBACK can trigger 30s idle teardown.
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ["USER_MEDIA"],
    justification: "Capture tab audio stream for K1 local WebSocket verification",
  });
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === "GET_STATE") {
    sendResponse(currentState);
    return false;
  }

  if (message.type === "OFFSCREEN_STATUS") {
    currentState = { ...currentState, ...message.state };
    chrome.runtime.sendMessage({ type: "POPUP_STATE", state: currentState }).catch(() => {});
    return false;
  }

  if (message.type === "START_CAPTURE") {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || !tab.id) {
          throw new Error("No active tab found");
        }
        await chrome.storage.local.set({
          wsUrl: message.wsUrl,
          token: message.token,
          durationSec: message.durationSec,
        });

        const streamId = await chrome.tabCapture.getMediaStreamId({
          targetTabId: tab.id,
        });
        await ensureOffscreenDocument();

        currentState = {
          recording: true,
          status: `Capturing tab: ${tab.title || tab.url || tab.id}`,
          elapsedSec: 0,
          rmsDb: -90,
          bytesSent: 0,
          error: null,
        };

        await chrome.runtime.sendMessage({
          type: "OFFSCREEN_START",
          streamId,
          wsUrl: message.wsUrl,
          token: message.token,
          durationSec: message.durationSec,
        });
        sendResponse({ ok: true, state: currentState });
      } catch (err) {
        currentState = {
          ...currentState,
          recording: false,
          status: "Error",
          error: String(err && err.message ? err.message : err),
        };
        sendResponse({ ok: false, error: currentState.error, state: currentState });
      }
    })();
    return true;
  }

  if (message.type === "STOP_CAPTURE") {
    chrome.runtime.sendMessage({ type: "OFFSCREEN_STOP" }).catch(() => {});
    currentState = { ...currentState, recording: false, status: "Stopped" };
    sendResponse({ ok: true, state: currentState });
    return false;
  }

  return false;
});
