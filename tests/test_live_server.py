"""End-to-end tests for the live WebSocket translation server and pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from engine.gpu import MLXExecutor
from engine.pipeline import EngineRuntime, float32_to_pcm16_bytes
from engine.protocols import MatchContext, Phrase, SpeechChunk, TranslationResult
from engine.server import create_live_app


class FakeStreamingSession:
    input_sample_rate = 16000
    done = False

    def __init__(self) -> None:
        self._samples = 0
        self._emitted = False

    def feed(self, samples: np.ndarray) -> None:
        self._samples += len(samples)

    def step(self, *, max_decode_tokens: int = 4) -> list[str]:
        if not self._emitted and self._samples >= 3200:
            self._emitted = True
            return ["O", " primeiro", " remate", " é", " do", " Guiraci."]
        return []

    def close(self) -> None:
        self.done = True


class FakeASRBackend:
    def create_session(self, *, transcription_delay_ms: int, max_tokens: int) -> FakeStreamingSession:
        return FakeStreamingSession()


class FakeTranslator:
    def __init__(self) -> None:
        self.context = MatchContext()
        self.system_prompt = ""

    def set_match_context(self, context: MatchContext, system_prompt: str) -> None:
        self.context = context
        self.system_prompt = system_prompt

    def translate(
        self,
        phrase: Phrase,
        history: list[tuple[str, str]],
        *,
        concise: bool = False,
    ) -> TranslationResult:
        return TranslationResult(
            source_pt=phrase.text,
            english_gb=f"EN: {phrase.text}",
            skipped=False,
            t_start=phrase.t_start,
            t_end=phrase.t_end,
            mt_ms=12.0,
        )


class FakeSpeaker:
    def __init__(self) -> None:
        self.voice = "bm_george"

    def synthesize(self, text: str, *, speed: float = 1.0) -> SpeechChunk:
        # 100 ms of non-silent 24 kHz sine wave
        t = np.linspace(0.0, 0.1, 2400, dtype=np.float32)
        audio = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        return SpeechChunk(
            audio=audio,
            sample_rate=24000,
            english_gb=text,
            speed=speed,
            t_start=0.0,
            t_end=0.1,
            tts_ms=8.0,
        )


def _make_runtime() -> EngineRuntime:
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    runtime = EngineRuntime(
        cfg,
        executor=MLXExecutor(),
        asr_backend=FakeASRBackend(),
        translator=FakeTranslator(),
        speaker=FakeSpeaker(),
    )
    runtime.warmup()
    return runtime


def test_health_and_context_endpoints() -> None:
    runtime = _make_runtime()
    try:
        app = create_live_app(runtime=runtime, expected_token="secret-token")
        client = TestClient(app)

        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ready"] is True
        assert body["voice"] == "bm_george"

        # Unauthorized context update fails
        unauth = client.post("/api/context", json={"squad_text": "Guirassy"})
        assert unauth.status_code == 401

        # Authorized squad update succeeds and refreshes MatchContext
        ok = client.post(
            "/api/context",
            headers={"x-auth-token": "secret-token"},
            json={"squad_text": "RB Leipzig vs Borussia Dortmund\nGuirassy, Orbán, Henrichs"},
        )
        assert ok.status_code == 200
        ctx_body = ok.json()
        assert ctx_body["ok"] is True
        assert "Guirassy" in ctx_body["players_preview"]
        assert runtime.context.home_team == "RB Leipzig"
    finally:
        runtime.shutdown()


def test_ws_rejects_bad_origin_and_bad_token() -> None:
    runtime = _make_runtime()
    try:
        app = create_live_app(runtime=runtime, expected_token="secret-token")
        client = TestClient(app)

        with (
            pytest.raises(WebSocketDisconnect) as exc_origin,
            client.websocket_connect(
                "/ws/translate?token=secret-token",
                headers={"origin": "https://evil.example"},
            ),
        ):
            pass
        assert exc_origin.value.code == 1008

        with (
            pytest.raises(WebSocketDisconnect) as exc_token,
            client.websocket_connect(
                "/ws/translate?token=wrong",
                headers={"origin": "chrome-extension://abcdefghijklmnop"},
            ),
        ):
            pass
        assert exc_token.value.code == 1008
    finally:
        runtime.shutdown()


def test_ws_live_translation_streams_audio_and_telemetry() -> None:
    runtime = _make_runtime()
    runtime.set_squad_text("RB Leipzig vs Borussia Dortmund\nGuirassy, Orbán")
    try:
        app = create_live_app(runtime=runtime, expected_token="secret-token")
        client = TestClient(app)

        with client.websocket_connect(
            "/ws/translate?token=secret-token&preset=fast&voice=bm_george",
            headers={"origin": "chrome-extension://abcdefghijklmnop"},
        ) as ws:
            ready = json.loads(ws.receive_text())
            assert ready["type"] == "ready"
            assert ready["preset"] == "fast"
            assert ready["sample_rate"] == 24000

            # Live control updates
            ws.send_text(json.dumps({"type": "set_preset", "preset": "ultra"}))
            ack_preset = json.loads(ws.receive_text())
            assert ack_preset == {"type": "ack", "preset": "ultra"}

            ws.send_text(json.dumps({"type": "set_voice", "voice": "bf_emma"}))
            ack_voice = json.loads(ws.receive_text())
            assert ack_voice == {"type": "ack", "voice": "bf_emma"}
            assert runtime.voice == "bf_emma"

            # Stream 400 ms of audible 16 kHz PCM16 frames followed by 400 ms of silence
            t = np.linspace(0.0, 0.04, 640, dtype=np.float32)
            speech_frame = float32_to_pcm16_bytes(0.2 * np.sin(2.0 * np.pi * 300.0 * t))
            silent_frame = float32_to_pcm16_bytes(np.zeros(640, dtype=np.float32))
            for _ in range(10):
                ws.send_bytes(speech_frame)
            for _ in range(10):
                ws.send_bytes(silent_frame)

            # Receive telemetry JSON followed by 24 kHz PCM16 audio bytes
            tel = json.loads(ws.receive_text())
            assert tel["type"] == "telemetry"
            # Verify NameResolver fixed "Guiraci" -> "Guirassy" inside the live pipeline!
            assert "Guirassy" in tel["pt"]
            assert "Guirassy" in tel["en"]
            assert tel["voice"] == "bf_emma"

            pcm24 = ws.receive_bytes()
            assert len(pcm24) == 2400 * 2  # 2400 int16 samples

            ws.send_text(json.dumps({"type": "stop"}))
    finally:
        runtime.shutdown()
