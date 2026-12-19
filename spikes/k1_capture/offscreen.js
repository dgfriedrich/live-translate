// Offscreen document: captures tab audio-only, replays it locally so the tab
// remains audible, and streams 16 kHz mono Int16 PCM frames to 127.0.0.1:8765.

let mediaStream = null;
let audioCtx = null;
let workletNode = null;
let ws = null;
let stopTimer = null;
let statusTimer = null;
let startTimeMs = 0;
let bytesSent = 0;
let lastRmsDb = -90;

function emitStatus(partial) {
  chrome.runtime
    .sendMessage({
      type: "OFFSCREEN_STATUS",
      state: {
        elapsedSec: startTimeMs ? (Date.now() - startTimeMs) / 1000 : 0,
        rmsDb: lastRmsDb,
        bytesSent,
        ...partial,
      },
    })
    .catch(() => {});
}

async function cleanup(finalStatus, error = null) {
  if (stopTimer) {
    clearTimeout(stopTimer);
    stopTimer = null;
  }
  if (statusTimer) {
    clearInterval(statusTimer);
    statusTimer = null;
  }
  if (workletNode) {
    try {
      workletNode.port.onmessage = null;
      workletNode.disconnect();
    } catch (_) {}
    workletNode = null;
  }
  if (audioCtx) {
    try {
      await audioCtx.close();
    } catch (_) {}
    audioCtx = null;
  }
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }
  if (ws) {
    try {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "stop" }));
      }
      ws.close();
    } catch (_) {}
    ws = null;
  }
  emitStatus({ recording: false, status: finalStatus, error });
}

async function startCapture({ streamId, wsUrl, token, durationSec }) {
  await cleanup("Restarting");
  bytesSent = 0;
  lastRmsDb = -90;
  startTimeMs = Date.now();

  try {
    // Audio-only tabCapture (video: false)
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        mandatory: {
          chromeMediaSource: "tab",
          chromeMediaSourceId: streamId,
        },
      },
      video: false,
    });

    audioCtx = new AudioContext();
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }
    const source = audioCtx.createMediaStreamSource(mediaStream);

    // IMPORTANT: tabCapture mutes the tab by default. Replay to destination immediately.
    const monitorGain = audioCtx.createGain();
    monitorGain.gain.value = 1.0;
    source.connect(monitorGain);
    monitorGain.connect(audioCtx.destination);

    // Capture branch: full-level un-ducked audio -> 16 kHz mono Int16 PCM
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("capture-processor.js"));
    workletNode = new AudioWorkletNode(audioCtx, "k1-capture-processor");
    source.connect(workletNode);

    const url = new URL(wsUrl);
    if (token) {
      url.searchParams.set("token", token);
    }

    ws = new WebSocket(url.toString());
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      emitStatus({ recording: true, status: "Recording & streaming PCM..." });
    };

    ws.onerror = () => {
      cleanup("WebSocket error", "Failed to connect to local recorder (check token & server)");
    };

    ws.onclose = (ev) => {
      if (mediaStream) {
        cleanup(`Closed (${ev.code})`, ev.reason || null);
      }
    };

    workletNode.port.onmessage = (event) => {
      const { pcm, rms } = event.data;
      lastRmsDb = rms > 1e-6 ? Math.round(20 * Math.log10(rms)) : -90;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(pcm);
        bytesSent += pcm.byteLength;
      }
    };

    statusTimer = setInterval(() => {
      emitStatus({ recording: true, status: "Recording..." });
    }, 500);

    const maxMs = Math.max(5, Number(durationSec) || 60) * 1000;
    stopTimer = setTimeout(() => {
      cleanup("Completed (WAV saved)");
    }, maxMs);
  } catch (err) {
    await cleanup("Capture failed", String(err && err.message ? err.message : err));
  }
}

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === "OFFSCREEN_START") {
    startCapture(message);
  } else if (message.type === "OFFSCREEN_STOP") {
    cleanup("Stopped by user");
  }
});
