// Popup controller for Live Football Translator (PT-PT -> EN-GB).

const HTTP_BASE = "http://127.0.0.1:8765";

const el = {
  statusPill: document.getElementById("statusPill"),
  toggleBtn: document.getElementById("toggleBtn"),
  muteOrigBtn: document.getElementById("muteOrigBtn"),
  errorBanner: document.getElementById("errorBanner"),
  statLatency: document.getElementById("statLatency"),
  statGpu: document.getElementById("statGpu"),
  statDropped: document.getElementById("statDropped"),
  statRms: document.getElementById("statRms"),
  captionBox: document.getElementById("captionBox"),
  captionEn: document.getElementById("captionEn"),
  captionPt: document.getElementById("captionPt"),
  origVol: document.getElementById("origVol"),
  origVolLabel: document.getElementById("origVolLabel"),
  enVol: document.getElementById("enVol"),
  enVolLabel: document.getElementById("enVolLabel"),
  duckDepth: document.getElementById("duckDepth"),
  duckDepthLabel: document.getElementById("duckDepthLabel"),
  centerReduce: document.getElementById("centerReduce"),
  presetSelect: document.getElementById("presetSelect"),
  voiceSelect: document.getElementById("voiceSelect"),
  tokenInput: document.getElementById("tokenInput"),
  healthBadge: document.getElementById("healthBadge"),
  showCaptions: document.getElementById("showCaptions"),
  leagueSelect: document.getElementById("leagueSelect"),
  fetchMatchesBtn: document.getElementById("fetchMatchesBtn"),
  matchPickerRow: document.getElementById("matchPickerRow"),
  matchSelect: document.getElementById("matchSelect"),
  loadLineupBtn: document.getElementById("loadLineupBtn"),
  squadText: document.getElementById("squadText"),
  squadStatus: document.getElementById("squadStatus"),
  applySquadBtn: document.getElementById("applySquadBtn"),
};

let currentState = { active: false };
let currentMuted = false;

function formatElapsed(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function renderState(state) {
  currentState = state || { active: false };

  if (currentState.active) {
    el.statusPill.className = "pill pill-live";
    el.statusPill.textContent = `LIVE ${formatElapsed(currentState.elapsedSec)}`;
    el.toggleBtn.className = "btn btn-danger";
    el.toggleBtn.textContent = "Stop Translation";
  } else if (currentState.error) {
    el.statusPill.className = "pill pill-error";
    el.statusPill.textContent = "ERROR";
    el.toggleBtn.className = "btn btn-primary";
    el.toggleBtn.textContent = "Start Translation";
  } else {
    el.statusPill.className = "pill pill-idle";
    el.statusPill.textContent = "IDLE";
    el.toggleBtn.className = "btn btn-primary";
    el.toggleBtn.textContent = "Start Translation";
  }

  if (currentState.error) {
    el.errorBanner.textContent = currentState.error;
    el.errorBanner.classList.remove("hidden");
  } else {
    el.errorBanner.classList.add("hidden");
  }

  if (currentState.active && typeof currentState.rmsDb === "number") {
    el.statRms.textContent = currentState.rmsDb <= -85 ? "Silent" : `${currentState.rmsDb} dB`;
  } else {
    el.statRms.textContent = "—";
  }

  const tel = currentState.telemetry;
  if (tel) {
    const lEnd = (tel.l_end_ms / 1000).toFixed(1);
    const lStart = (tel.l_start_ms / 1000).toFixed(1);
    el.statLatency.textContent = `${lEnd}s / ${lStart}s`;
    el.statGpu.textContent = `${tel.gpu_pct}%`;
    el.statDropped.textContent = String(tel.dropped ?? 0);
    el.captionEn.textContent = tel.en || "";
    el.captionPt.textContent = tel.pt || "";
  } else if (!currentState.active) {
    el.statLatency.textContent = "—";
    el.statGpu.textContent = "—";
    el.statDropped.textContent = "0";
  }
}

function renderMuteButton() {
  if (currentMuted) {
    el.muteOrigBtn.classList.add("active-mute");
    el.muteOrigBtn.textContent = "Orig Muted";
  } else {
    el.muteOrigBtn.classList.remove("active-mute");
    el.muteOrigBtn.textContent = "Mute Orig";
  }
}

function renderCaptionVisibility() {
  el.captionBox.classList.toggle("hidden", !el.showCaptions.checked);
}

function pushAudioSettings() {
  const origVol = Number(el.origVol.value) / 100;
  const enVol = Number(el.enVol.value) / 100;
  const duckDepth = Number(el.duckDepth.value) / 100;
  const centerReduce = el.centerReduce.checked;

  el.origVolLabel.textContent = `${el.origVol.value}%`;
  el.enVolLabel.textContent = `${el.enVol.value}%`;
  el.duckDepthLabel.textContent = `${el.duckDepth.value}%`;

  chrome.runtime.sendMessage({
    type: "UPDATE_AUDIO",
    audio: { origVol, enVol, muted: currentMuted, duckDepth, centerReduce },
  });
}

function pushEngineSettings() {
  chrome.runtime.sendMessage({
    type: "UPDATE_ENGINE",
    engine: {
      preset: el.presetSelect.value,
      voice: el.voiceSelect.value,
    },
  });
}

async function checkHealth() {
  try {
    const resp = await fetch(`${HTTP_BASE}/api/health`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    el.healthBadge.className = "health health-ok";
    el.healthBadge.textContent = data.ready ? "Engine ready" : "Warming up…";
    if (data.squad_count > 0) {
      const label = data.home_team
        ? `${data.home_team} vs ${data.away_team} (${data.squad_count})`
        : `${data.squad_count} players loaded`;
      el.squadStatus.textContent = label;
    }
  } catch (_) {
    el.healthBadge.className = "health health-off";
    el.healthBadge.textContent = "Engine offline";
  }
}

async function loadInitial() {
  const resp = await chrome.runtime.sendMessage({ type: "GET_STATE" });
  const settings = resp.settings || {};

  el.origVol.value = Math.round((settings.origVol ?? 0.75) * 100);
  el.enVol.value = Math.round((settings.enVol ?? 1.0) * 100);
  el.duckDepth.value = Math.round((settings.duckDepth ?? 0.2) * 100);
  el.origVolLabel.textContent = `${el.origVol.value}%`;
  el.enVolLabel.textContent = `${el.enVol.value}%`;
  el.duckDepthLabel.textContent = `${el.duckDepth.value}%`;

  el.centerReduce.checked = settings.centerReduce !== false;
  currentMuted = Boolean(settings.muted);
  renderMuteButton();

  el.presetSelect.value = settings.preset || "fast";
  el.voiceSelect.value = settings.voice || "bm_george";
  el.tokenInput.value = settings.token || "";
  el.leagueSelect.value = settings.league || "por.1";
  el.squadText.value = settings.squadText || "";
  el.showCaptions.checked = Boolean(settings.showCaptions);
  renderCaptionVisibility();

  renderState(resp.state);
  checkHealth();
}

el.toggleBtn.addEventListener("click", async () => {
  if (currentState.active) {
    const resp = await chrome.runtime.sendMessage({ type: "STOP_LIVE" });
    renderState(resp.state);
    return;
  }

  const token = el.tokenInput.value.trim();
  if (!token) {
    el.errorBanner.textContent = "Paste the Auth Token printed by `uv run live-serve` first.";
    el.errorBanner.classList.remove("hidden");
    el.tokenInput.focus();
    return;
  }

  const resp = await chrome.runtime.sendMessage({
    type: "START_LIVE",
    settings: {
      token,
      origVol: Number(el.origVol.value) / 100,
      enVol: Number(el.enVol.value) / 100,
      muted: currentMuted,
      duckDepth: Number(el.duckDepth.value) / 100,
      centerReduce: el.centerReduce.checked,
      preset: el.presetSelect.value,
      voice: el.voiceSelect.value,
    },
  });
  renderState(resp.state);
});

el.muteOrigBtn.addEventListener("click", () => {
  currentMuted = !currentMuted;
  renderMuteButton();
  pushAudioSettings();
});

el.origVol.addEventListener("input", pushAudioSettings);
el.enVol.addEventListener("input", pushAudioSettings);
el.duckDepth.addEventListener("input", pushAudioSettings);
el.centerReduce.addEventListener("change", pushAudioSettings);

el.presetSelect.addEventListener("change", pushEngineSettings);
el.voiceSelect.addEventListener("change", pushEngineSettings);

el.tokenInput.addEventListener("change", () => {
  chrome.runtime.sendMessage({
    type: "SAVE_SETTINGS",
    settings: { token: el.tokenInput.value.trim() },
  });
});

el.showCaptions.addEventListener("change", () => {
  renderCaptionVisibility();
  chrome.runtime.sendMessage({
    type: "SAVE_SETTINGS",
    settings: { showCaptions: el.showCaptions.checked },
  });
});

el.fetchMatchesBtn.addEventListener("click", async () => {
  const token = el.tokenInput.value.trim();
  if (!token) {
    el.squadStatus.textContent = "Enter Auth Token first";
    return;
  }
  const league = el.leagueSelect.value;
  chrome.runtime.sendMessage({ type: "SAVE_SETTINGS", settings: { league } });
  el.squadStatus.textContent = "Fetching matches…";

  try {
    const resp = await fetch(`${HTTP_BASE}/api/matches?league=${encodeURIComponent(league)}`, {
      headers: { "x-auth-token": token },
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    el.matchSelect.innerHTML = "";
    if (!data.matches || data.matches.length === 0) {
      el.matchPickerRow.classList.add("hidden");
      el.squadStatus.textContent = "No matches found today";
      return;
    }
    for (const m of data.matches) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.name} (${m.status || ""})`;
      el.matchSelect.appendChild(opt);
    }
    el.matchPickerRow.classList.remove("hidden");
    el.squadStatus.textContent = `${data.matches.length} matches found`;
  } catch (err) {
    el.squadStatus.textContent = `Fetch failed: ${err.message}`;
  }
});

el.loadLineupBtn.addEventListener("click", async () => {
  const token = el.tokenInput.value.trim();
  const eventId = el.matchSelect.value;
  if (!token || !eventId) return;
  el.squadStatus.textContent = "Loading lineup…";

  try {
    const resp = await fetch(`${HTTP_BASE}/api/context`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-auth-token": token,
      },
      body: JSON.stringify({
        espn_event_id: eventId,
        league: el.leagueSelect.value,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    el.squadStatus.textContent = `Loaded ${data.home_team} vs ${data.away_team} (${data.squad_count} players)`;
  } catch (err) {
    el.squadStatus.textContent = `Lineup failed: ${err.message}`;
  }
});

el.applySquadBtn.addEventListener("click", async () => {
  const token = el.tokenInput.value.trim();
  if (!token) {
    el.squadStatus.textContent = "Enter Auth Token first";
    return;
  }
  const squadText = el.squadText.value;
  chrome.runtime.sendMessage({ type: "SAVE_SETTINGS", settings: { squadText } });
  el.squadStatus.textContent = "Applying squad…";

  try {
    const resp = await fetch(`${HTTP_BASE}/api/context`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-auth-token": token,
      },
      body: JSON.stringify({ squad_text: squadText }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    el.squadStatus.textContent = `Active: ${data.squad_count} players`;
  } catch (err) {
    el.squadStatus.textContent = `Apply failed: ${err.message}`;
  }
});

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === "POPUP_STATE") {
    renderState(message.state);
  }
});

loadInitial();
