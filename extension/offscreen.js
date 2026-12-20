// Offscreen document for Live Football Translator (PT-PT -> EN-GB).
// Runs in a USER_MEDIA-only offscreen context (no chrome.storage access; settings come from background.js).
//
// Audio graph:
//   Capture branch (always un-ducked raw audio):
//     source -> captureNode (16 kHz mono Int16 PCM) -> WebSocket binary frames
//
//   Original broadcast branch (smart ducking + optional Mid/Side center reduction):
//     source -> stereoIn -> splitter(2)
//       Mid  M = 0.5*(L+R) -> midDuckGain  -> merger(0, 1)
//       Side S = 0.5*(L-R) -> sideDuckGain -> merger(0) & sideInv(-1) -> merger(1)
//     merger -> origUserGain (origVol / mute) -> audioCtx.destination
//
//   English commentary branch:
//     playbackNode (24 kHz Int16 PCM ring buffer) -> englishGain -> audioCtx.destination

let mediaStream = null;
let audioCtx = null;
let captureNode = null;
let playbackNode = null;
let midDuckGain = null;
let sideDuckGain = null;
let origUserGain = null;
let englishGain = null;
let ws = null;

let duckReleaseTimer = null;
let statusTimer = null;
let isSpeaking = false;
let isCleaningUp = false;
let lastRmsDb = -90;
let startTimeMs = 0;

let audioSettings = {
  origVol: 0.75,
  enVol: 1.0,
  muted: false,
  duckDepth: 0.2,
  centerReduce: true,
};

function emitStatus(partial) {
  chrome.runtime
    .sendMessage({
      type: "OFFSCREEN_STATUS",
      state: {
        elapsedSec: startTimeMs ? Math.floor((Date.now() - startTimeMs) / 1000) : 0,
        rmsDb: lastRmsDb,
        speaking: isSpeaking,
        ...partial,
      },
    })
    .catch(() => {});
}

function emitTelemetry(telemetry) {
  chrome.runtime
    .sendMessage({
      type: "OFFSCREEN_TELEMETRY",
      telemetry,
    })
    .catch(() => {});
}

function rampGain(param, target, durationSec) {
  if (!audioCtx || !param) return;
  const now = audioCtx.currentTime;
  param.cancelScheduledValues(now);
  param.setValueAtTime(param.value, now);
  if (durationSec <= 0.002) {
    param.setValueAtTime(target, now);
  } else {
    param.linearRampToValueAtTime(target, now + durationSec);
  }
}

function applyUserGains() {
  if (!audioCtx) return;
  const origTarget = audioSettings.muted ? 0.0 : Math.max(0.0, Math.min(1.0, audioSettings.origVol));
  const enTarget = Math.max(0.0, Math.min(1.5, audioSettings.enVol));
  rampGain(origUserGain ? origUserGain.gain : null, origTarget, 0.025);
  rampGain(englishGain ? englishGain.gain : null, enTarget, 0.025);

  // If currently ducked, smoothly adjust to updated duckDepth / centerReduce
  if (isSpeaking) {
    applyDuckState(true, 0.06);
  }
}

function applyDuckState(ducked, rampSec) {
  if (!audioCtx || !midDuckGain || !sideDuckGain) return;
  if (!ducked) {
    rampGain(midDuckGain.gain, 1.0, rampSec);
    rampGain(sideDuckGain.gain, 1.0, rampSec);
    return;
  }

  const depth = Math.max(0.0, Math.min(0.6, Number(audioSettings.duckDepth) || 0.2));
  if (audioSettings.centerReduce) {
    // Duck center-panned Portuguese commentator deeper while preserving wide stereo stadium crowd
    const midTarget = Math.max(0.05, depth * 0.6);
    const sideTarget = Math.min(0.8, Math.max(depth, 0.55));
    rampGain(midDuckGain.gain, midTarget, rampSec);
    rampGain(sideDuckGain.gain, sideTarget, rampSec);
  } else {
    rampGain(midDuckGain.gain, depth, rampSec);
    rampGain(sideDuckGain.gain, depth, rampSec);
  }
}

function handleSpeakingChange(speaking) {
  isSpeaking = speaking;
  if (duckReleaseTimer) {
    clearTimeout(duckReleaseTimer);
    duckReleaseTimer = null;
  }
  if (speaking) {
    // Fast 80 ms attack before English speech dominates
    applyDuckState(true, 0.08);
  } else {
    // Hold ducked through short (<550 ms) inter-phrase pauses, then 350 ms smooth release
    duckReleaseTimer = setTimeout(() => {
      duckReleaseTimer = null;
      if (!isSpeaking) {
        applyDuckState(false, 0.35);
      }
    }, 550);
  }
}

function restoreOriginalImmediately() {
  if (duckReleaseTimer) {
    clearTimeout(duckReleaseTimer);
    duckReleaseTimer = null;
  }
  isSpeaking = false;
  applyDuckState(false, 0.0);
  if (playbackNode) {
    try {
      playbackNode.port.postMessage({ type: "clear" });
    } catch (_) {}
  }
}

async function cleanup(finalStatus, error = null) {
  if (isCleaningUp) return;
  isCleaningUp = true;

  try {
    restoreOriginalImmediately();
    if (statusTimer) {
      clearInterval(statusTimer);
      statusTimer = null;
    }
    if (captureNode) {
      try {
        captureNode.port.onmessage = null;
        captureNode.disconnect();
      } catch (_) {}
      captureNode = null;
    }
    if (playbackNode) {
      try {
        playbackNode.port.onmessage = null;
        playbackNode.disconnect();
      } catch (_) {}
      playbackNode = null;
    }
    midDuckGain = null;
    sideDuckGain = null;
    origUserGain = null;
    englishGain = null;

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
      const sock = ws;
      ws = null;
      try {
        sock.onopen = null;
        sock.onmessage = null;
        sock.onerror = null;
        sock.onclose = null;
        if (sock.readyState === WebSocket.OPEN) {
          sock.send(JSON.stringify({ type: "stop" }));
        }
        sock.close();
      } catch (_) {}
    }
    startTimeMs = 0;
    lastRmsDb = -90;
    emitStatus({ active: false, status: finalStatus, error });
  } finally {
    isCleaningUp = false;
  }
}

async function startLive({ streamId, settings }) {
  await cleanup("Restarting");
  audioSettings = {
    origVol: settings.origVol ?? 0.75,
    enVol: settings.enVol ?? 1.0,
    muted: Boolean(settings.muted),
    duckDepth: settings.duckDepth ?? 0.2,
    centerReduce: settings.centerReduce !== false,
  };
  startTimeMs = Date.now();
  lastRmsDb = -90;
  isSpeaking = false;

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        mandatory: {
          chromeMediaSource: "tab",
          chromeMediaSourceId: streamId,
        },
      },
      video: false,
    });

    // If user closes or navigates away in a way that ends capture track, clean up gracefully
    for (const track of mediaStream.getAudioTracks()) {
      track.onended = () => {
        cleanup("Tab capture ended");
      };
    }

    audioCtx = new AudioContext({ latencyHint: "interactive" });
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }

    const source = audioCtx.createMediaStreamSource(mediaStream);

    // 1. Original broadcast branch (replayed immediately so tabCapture never leaves user in silence)
    const stereoIn = audioCtx.createGain();
    stereoIn.channelCount = 2;
    stereoIn.channelCountMode = "explicit";
    stereoIn.channelInterpretation = "speakers";

    const splitter = audioCtx.createChannelSplitter(2);
    const merger = audioCtx.createChannelMerger(2);

    const midL = audioCtx.createGain();
    midL.gain.value = 0.5;
    const midR = audioCtx.createGain();
    midR.gain.value = 0.5;
    midDuckGain = audioCtx.createGain();
    midDuckGain.gain.value = 1.0;

    const sideL = audioCtx.createGain();
    sideL.gain.value = 0.5;
    const sideR = audioCtx.createGain();
    sideR.gain.value = -0.5;
    sideDuckGain = audioCtx.createGain();
    sideDuckGain.gain.value = 1.0;
    const sideInv = audioCtx.createGain();
    sideInv.gain.value = -1.0;

    origUserGain = audioCtx.createGain();
    origUserGain.gain.value = audioSettings.muted ? 0.0 : audioSettings.origVol;

    source.connect(stereoIn);
    stereoIn.connect(splitter);

    splitter.connect(midL, 0);
    splitter.connect(midR, 1);
    midL.connect(midDuckGain);
    midR.connect(midDuckGain);
    midDuckGain.connect(merger, 0, 0);
    midDuckGain.connect(merger, 0, 1);

    splitter.connect(sideL, 0);
    splitter.connect(sideR, 1);
    sideL.connect(sideDuckGain);
    sideR.connect(sideDuckGain);
    sideDuckGain.connect(merger, 0, 0);
    sideDuckGain.connect(sideInv);
    sideInv.connect(merger, 0, 1);

    merger.connect(origUserGain);
    origUserGain.connect(audioCtx.destination);

    // 2. Capture branch (un-ducked raw tab audio -> 16 kHz mono Int16 PCM)
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("worklets/capture-processor.js"));
    captureNode = new AudioWorkletNode(audioCtx, "live-capture-processor");
    source.connect(captureNode);

    // 3. English playback branch (24 kHz mono Int16 PCM ring buffer -> speakers)
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("worklets/playback-processor.js"));
    playbackNode = new AudioWorkletNode(audioCtx, "live-playback-processor", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });
    englishGain = audioCtx.createGain();
    englishGain.gain.value = audioSettings.enVol;
    playbackNode.connect(englishGain);
    englishGain.connect(audioCtx.destination);

    playbackNode.port.onmessage = (event) => {
      const msg = event.data;
      if (msg && msg.type === "speaking") {
        handleSpeakingChange(Boolean(msg.speaking));
      }
    };

    // 4. Authenticated local WebSocket connection
    const wsUrl = new URL(settings.wsUrl || "ws://127.0.0.1:8765/ws/translate");
    if (settings.token) {
      wsUrl.searchParams.set("token", settings.token.trim());
    }
    if (settings.preset) {
      wsUrl.searchParams.set("preset", settings.preset);
    }
    if (settings.voice) {
      wsUrl.searchParams.set("voice", settings.voice);
    }

    ws = new WebSocket(wsUrl.toString());
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      emitStatus({ active: true, status: "Live — translating PT → EN", error: null });
    };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        if (playbackNode) {
          playbackNode.port.postMessage({ type: "chunk", pcm: event.data }, [event.data]);
        }
        return;
      }
      if (typeof event.data === "string") {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === "telemetry") {
            emitTelemetry(msg);
          } else if (msg.type === "ready") {
            emitStatus({
              active: true,
              status: `Live (${msg.preset} · ${msg.voice})`,
              error: null,
            });
          } else if (msg.type === "ack") {
            emitStatus({ active: true, error: null });
          }
        } catch (_) {}
      }
    };

    ws.onerror = () => {
      restoreOriginalImmediately();
      cleanup("Connection error", "Could not connect to 127.0.0.1:8765 (check server & auth token)");
    };

    ws.onclose = (ev) => {
      restoreOriginalImmediately();
      if (mediaStream) {
        const detail =
          ev.code === 1008
            ? "Rejected by server (check Auth Token)"
            : ev.reason || (ev.code === 1000 ? null : `Disconnected (${ev.code})`);
        cleanup(detail ? "Disconnected" : "Stopped", detail);
      }
    };

    captureNode.port.onmessage = (event) => {
      const { pcm, rms } = event.data;
      lastRmsDb = rms > 1e-6 ? Math.round(20 * Math.log10(rms)) : -90;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(pcm);
      }
    };

    statusTimer = setInterval(() => {
      emitStatus({ active: true });
    }, 1000);
  } catch (err) {
    await cleanup("Capture failed", String(err && err.message ? err.message : err));
  }
}

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === "OFFSCREEN_START") {
    startLive(message);
  } else if (message.type === "OFFSCREEN_STOP") {
    cleanup("Stopped");
  } else if (message.type === "OFFSCREEN_AUDIO_SETTINGS") {
    audioSettings = { ...audioSettings, ...message.audio };
    applyUserGains();
  } else if (message.type === "OFFSCREEN_ENGINE_SETTINGS") {
    if (ws && ws.readyState === WebSocket.OPEN) {
      if (message.engine.preset) {
        ws.send(JSON.stringify({ type: "set_preset", preset: message.engine.preset }));
      }
      if (message.engine.voice) {
        ws.send(JSON.stringify({ type: "set_voice", voice: message.engine.voice }));
      }
    }
  }
});
