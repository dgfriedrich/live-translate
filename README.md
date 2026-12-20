# Live Football Audio Translator (`pt-PT` → `en-GB`)

On-device, low-latency live football commentary translation from **European Portuguese** to **British English**, engineered for **Apple Silicon (Apple M5, 32 GB unified memory, macOS 27 Golden Gate)** and **Brave** (`dazn.com/en-PT/`).

> **Verified on Apple M5 (32 GB, 153.6 GB/s):**
> `Nemotron 3.5 0.6B 8-bit` (560 ms streaming ASR, 8.6% GPU) + `Qwen3-4B-4bit` (0 invented events, 11.9% GPU) + `Kokoro-82M` (`en-GB`, 4.8% GPU) = **25.3% total GPU**, `0.18 s` max ASR lag, `~1.5 s` end-of-phrase latency (`~3.7 s` start-of-phrase).

---

## Live Match Quickstart (Brave + DAZN Portugal)

### 1. Start the local MLX translation server
```bash
git pull
uv sync
uv run live-serve
```
Wait ~10–15 seconds for Metal shaders to warm up, then copy the **Auth Token** printed in the terminal.

### 2. Load the Brave Extension (`extension/`)
If your Brave browser runs in a **non-admin macOS user account** while Terminal runs as an admin account, copy the extension to `/Users/Shared/` first:
```bash
rm -rf /Users/Shared/live_translate_ext
cp -R extension /Users/Shared/live_translate_ext
chmod -R a+rX /Users/Shared/live_translate_ext
```
Then in **Brave**:
1. Open `brave://extensions` and enable **Developer mode**.
2. Click **Load unpacked** → press `⌘ + Shift + G` → enter `/Users/Shared/live_translate_ext` (or your repo's `extension/` folder if using one macOS account).
3. Pin **Live Football Translator (PT → EN)** to the toolbar.

### 3. Watch live on `dazn.com/en-PT/`
1. Open your match on `dazn.com/en-PT/` and start playback.
2. Click the extension icon, paste the **Auth Token**, optionally load the match squad under **Match Squads**, and click **Start Translation**.
3. Tune **Original / Stadium**, **English Commentary**, **Duck Original To**, **Latency Preset** (`ultra` / `fast` / `balanced`), and **British Voice** (`George`, `Fable`, `Emma`, `Lewis`) live mid-match without restarting.

---

## Prerequisites (MacBook M5, macOS 27 Golden Gate)

```bash
# 1. Install mandatory phonemiser fallback (without espeak-ng, Kokoro silently drops foreign player names)
brew install espeak-ng

# 2. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Clone and install Python 3.12 + Apple Silicon MLX dependencies
git clone https://github.com/dgfriedrich/live-translate.git
cd live-translate
uv python install 3.12
uv sync
```

---

## Phase 0 Kill-Test Runbook

### K0 — Hardware & Environment Check (1 min)
```bash
./spikes/k0_hardware.sh
```
Verifies Apple Silicon chip, unified memory, `espeak-ng`, Python 3.12, and MLX Metal availability.

### K1 — DAZN Portugal (`dazn.com/en-PT/`) Brave Capture Test (15 min — Run First!)
1. Start the local loopback WAV recorder (binds to `127.0.0.1:8765`, requires origin + random auth token):
   ```bash
   uv run k1-server --out clips/k1_dazn_test.wav --seconds 60
   ```
   Copy the one-time **Auth Token** printed in the terminal.
2. In **Brave**, open `brave://extensions`, enable **Developer mode**, click **Load unpacked**, and select `spikes/k1_capture/`.
3. Open a live or replay Portuguese match on `dazn.com/en-PT/`, click the **K1 Capture Test** extension icon, paste the token, and click **Record 60s**.
4. **Pass gate:**
   - You still hear the DAZN tab cleanly while recording (replayed via Web Audio).
   - `clips/k1_dazn_test.wav` plays back clear, audible 16 kHz Portuguese commentary (not silence).
   - If silent, test native macOS capture once; if that is also silent, DAZN blocks audio capture on macOS.

### K2 — European Portuguese (`pt-PT`) ASR Accuracy Under Crowd Noise
Place a ~10 min `pt-PT` match recording (including calm play, fast attack, a goal + roar, and ~2 min crowd-only) in `clips/match_sample.wav`, plus an optional hand-corrected `clips/match_sample.txt` and `clips/squad.txt`:
```bash
# Test Voxtral Realtime @ 480ms delay
uv run k2-asr --audio clips/match_sample.wav --delay-ms 480 --squad clips/squad.txt

# Compare against Voxtral @ 960ms delay
uv run k2-asr --audio clips/match_sample.wav --delay-ms 960 --squad clips/squad.txt
```
**Pass gate:** WER ≤ 20%, ≥ 80% squad player name recall after Name Resolver, zero hallucinated speech in crowd-only audio.

### K3 — Translation Quality & Preset Blind Test (`ultra` / `fast` / `balanced`)
Because the base Apple M5 has **153.6 GB/s** memory bandwidth, compare `Qwen3-1.7B-4bit` (~95 ms/phrase) against `Qwen3-4B-4bit` (~220 ms/phrase) and `TranslateGemma-4B-4bit`:
```bash
uv run k3-mt \
  --transcript clips/match_sample.txt \
  --squad clips/squad.txt \
  --models mlx-community/Qwen3-1.7B-4bit mlx-community/Qwen3-4B-4bit \
  --blind-out outputs/k3_blind_eval.md
```
**Pass gate:** ≥ 80% understandable & accurate, wrong team/player/call ≤ 5%, **0 invented goals/penalties/cards**.

### K4 — 15-Minute Sustained Concurrent GPU Load Test
Runs Voxtral streaming ASR (with session rotation), chosen Qwen translator (yielding every 4 tokens), and Kokoro-82M British English TTS together on the single MLX GPU thread while Brave plays 1080p DAZN video:
```bash
uv run k4-load --audio clips/match_sample.wav --minutes 15 --preset fast
```
**Pass gate:** ASR stays within 0.5 s of real time, no thermal slowdown, `L_start` / `L_end` within target range, and output WAV `outputs/k4_english.wav` sounds crisp.

### Audition Squad Pronunciation (`espeak-ng` + Kokoro Lexicon)
```bash
uv run audition-lexicon --squad clips/squad.txt --voice bm_george
```

---

## Development & Automated Tests (Linux or macOS)

```bash
uv sync --extra dev
uv run pytest -v
python3 bench/latency_sim.py
```

Private recordings in `clips/` and generated files in `outputs/` are git-ignored — never commit broadcast audio to this repository.