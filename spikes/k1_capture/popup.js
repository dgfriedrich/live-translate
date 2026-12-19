const wsUrlEl = document.getElementById("wsUrl");
const tokenEl = document.getElementById("token");
const durationEl = document.getElementById("duration");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const meterFill = document.getElementById("meterFill");
const statsEl = document.getElementById("stats");
const errorEl = document.getElementById("error");

function renderState(state) {
  if (!state) return;
  const db = typeof state.rmsDb === "number" ? state.rmsDb : -90;
  const pct = Math.max(0, Math.min(100, Math.round(((db + 65) / 65) * 100)));
  meterFill.style.width = `${pct}%`;
  meterFill.style.background = db > -55 ? "#0b6e4f" : "#d97706";

  const kb = ((state.bytesSent || 0) / 1024).toFixed(1);
  const sec = (state.elapsedSec || 0).toFixed(1);
  statsEl.textContent =
    `Status: ${state.status || "Idle"} | ${sec}s | ${kb} KB | Level: ${db} dBFS`;
  errorEl.textContent = state.error || "";
  startBtn.disabled = !!state.recording;
  stopBtn.disabled = !state.recording;
}

chrome.storage.local.get(["wsUrl", "token", "durationSec"], (saved) => {
  if (saved.wsUrl) wsUrlEl.value = saved.wsUrl;
  if (saved.token) tokenEl.value = saved.token;
  if (saved.durationSec) durationEl.value = saved.durationSec;
});

chrome.runtime.sendMessage({ type: "GET_STATE" }, renderState);

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "POPUP_STATE") {
    renderState(msg.state);
  }
});

startBtn.addEventListener("click", () => {
  errorEl.textContent = "";
  chrome.runtime.sendMessage(
    {
      type: "START_CAPTURE",
      wsUrl: wsUrlEl.value.trim(),
      token: tokenEl.value.trim(),
      durationSec: Number(durationEl.value) || 60,
    },
    (resp) => {
      if (resp && resp.state) renderState(resp.state);
      if (resp && !resp.ok && resp.error) errorEl.textContent = resp.error;
    }
  );
});

stopBtn.addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "STOP_CAPTURE" }, (resp) => {
    if (resp && resp.state) renderState(resp.state);
  });
});
