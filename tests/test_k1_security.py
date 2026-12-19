"""Tests for K1 loopback WebSocket origin/token auth and PCM audibility verdict."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from spikes.k1_recorder_server import analyze_pcm16, create_k1_app, validate_ws_request


def test_validate_ws_request_enforces_origin_and_token() -> None:
    assert validate_ws_request("chrome-extension://abcdef", "secret123", "secret123")[0] is True
    assert validate_ws_request("https://evil.example", "secret123", "secret123")[0] is False
    assert validate_ws_request(None, "secret123", "secret123")[0] is False
    assert validate_ws_request("chrome-extension://abcdef", "wrong", "secret123")[0] is False
    assert validate_ws_request("chrome-extension://abcdef", None, "secret123")[0] is False


def test_analyze_pcm16_distinguishes_silence_from_signal() -> None:
    silent = np.zeros(16000, dtype=np.int16).tobytes()
    s_stats = analyze_pcm16(silent, sample_rate=16000)
    assert s_stats["audible"] is False
    assert s_stats["duration_s"] == 1.0

    t = np.linspace(0.0, 1.0, 16000, endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16).tobytes()
    t_stats = analyze_pcm16(tone, sample_rate=16000)
    assert t_stats["audible"] is True
    assert t_stats["rms_db"] > -20.0


def test_k1_ws_rejects_unauthorized_and_records_valid_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "k1_out.wav"
    app = create_k1_app(out_path=wav_path, expected_token="tok-ok")
    client = TestClient(app)

    # Unauthorized origin must fail handshake / close with policy violation
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws/k1?token=tok-ok", headers={"origin": "https://dazn.com"}),
    ):
        pass

    # Wrong token must fail
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            "/ws/k1?token=bad-tok", headers={"origin": "chrome-extension://ext123"}
        ),
    ):
        pass

    # Valid origin + token records clean 16 kHz mono WAV
    pcm = (np.ones(1600, dtype=np.int16) * 2000).tobytes()
    with client.websocket_connect(
        "/ws/k1?token=tok-ok", headers={"origin": "chrome-extension://ext123"}
    ) as ws:
        ws.send_bytes(pcm)
        ws.send_text('{"type":"stop"}')

    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600


def test_k1_ws_honors_max_seconds_cap(tmp_path: Path) -> None:
    wav_path = tmp_path / "k1_capped.wav"
    app = create_k1_app(out_path=wav_path, expected_token="tok-cap", max_seconds=0.1)
    client = TestClient(app)

    # Send 0.2s of PCM -> server should cap cleanly at 0.1s (1600 samples)
    pcm = (np.ones(3200, dtype=np.int16) * 2000).tobytes()
    with client.websocket_connect(
        "/ws/k1?token=tok-cap", headers={"origin": "chrome-extension://ext123"}
    ) as ws:
        ws.send_bytes(pcm)

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnframes() == 1600

