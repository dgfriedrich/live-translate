"""Phase 0 K1 local loopback WebSocket WAV recorder.

Verifies that Brave `tabCapture` can capture audible (non-DRM-silenced) 16 kHz mono
PCM audio from dazn.com/en-PT/ over 127.0.0.1 with strict Origin + token checks.
"""

from __future__ import annotations

import argparse
import math
import secrets
import wave
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, status


def validate_ws_request(
    origin: str | None,
    provided_token: str | None,
    expected_token: str,
    allowed_origin_prefix: str = "chrome-extension://",
) -> tuple[bool, str]:
    """Verify Origin and constant-time auth token on local WebSocket connections."""
    if not origin or not origin.startswith(allowed_origin_prefix):
        return False, "Rejected: invalid or missing chrome-extension Origin"
    if not provided_token or not secrets.compare_digest(provided_token, expected_token):
        return False, "Rejected: invalid auth token"
    return True, "ok"


def analyze_pcm16(pcm_bytes: bytes, sample_rate: int = 16000) -> dict[str, float | bool]:
    """Compute duration, RMS dBFS, peak dBFS, and audibility verdict."""
    if not pcm_bytes:
        return {"duration_s": 0.0, "rms_db": -90.0, "peak_db": -90.0, "audible": False}
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    duration_s = len(samples) / sample_rate
    rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    rms_db = 20.0 * math.log10(rms) if rms > 1e-9 else -90.0
    peak_db = 20.0 * math.log10(peak) if peak > 1e-9 else -90.0
    return {
        "duration_s": round(duration_s, 2),
        "rms_db": round(rms_db, 1),
        "peak_db": round(peak_db, 1),
        "audible": rms_db > -55.0 and peak_db > -40.0,
    }


def create_k1_app(
    out_path: Path,
    expected_token: str,
    sample_rate: int = 16000,
    max_seconds: float | None = None,
) -> FastAPI:
    app = FastAPI(title="K1 DAZN Capture Recorder")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = (
        round(max_seconds * sample_rate * 2)
        if max_seconds is not None and max_seconds > 0
        else None
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "test": "k1"}

    @app.websocket("/ws/k1")
    async def ws_k1(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        token = ws.query_params.get("token")
        ok, reason = validate_ws_request(origin, token, expected_token)
        if not ok:
            print(f"[K1] {reason} (origin={origin!r})")
            await ws.close(code=status.WS_1008_POLICY_VIOLATION, reason=reason)
            return

        await ws.accept()
        print(f"[K1] Connected from {origin}. Recording 16 kHz mono PCM -> {out_path}")
        chunks: list[bytes] = []
        total_bytes = 0
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    chunk = msg["bytes"]
                    if max_bytes is not None and total_bytes + len(chunk) >= max_bytes:
                        remaining = max(0, max_bytes - total_bytes)
                        if remaining:
                            chunks.append(chunk[:remaining])
                        await ws.close(code=status.WS_1000_NORMAL_CLOSURE, reason="Reached --seconds limit")
                        break
                    chunks.append(chunk)
                    total_bytes += len(chunk)
                elif msg.get("text") and '"stop"' in msg["text"]:
                    break
        except WebSocketDisconnect:
            pass
        finally:
            raw = b"".join(chunks)
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(raw)
            stats = analyze_pcm16(raw, sample_rate=sample_rate)
            verdict = "PASS (audible audio captured!)" if stats["audible"] else (
                "FAIL (audio is silent — check tab volume or DAZN DRM protection)"
            )
            print(
                f"\n[K1] Saved {out_path} | duration={stats['duration_s']}s | "
                f"rms={stats['rms_db']} dBFS | peak={stats['peak_db']} dBFS\n"
                f"[K1] VERDICT: {verdict}\n"
            )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 K1 DAZN audio capture test server")
    parser.add_argument("--out", default="clips/k1_dazn_test.wav", help="Output WAV path")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (keep 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default 8765)")
    parser.add_argument("--token", default=None, help="Optional fixed auth token")
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Optional server-side recording cap in seconds (default: controlled by extension)",
    )
    args = parser.parse_args()

    token = args.token or secrets.token_urlsafe(16)
    out_path = Path(args.out)

    print("=" * 68)
    print("Phase 0 K1 — DAZN Portugal Brave Capture Recorder")
    print(f"  WebSocket : ws://{args.host}:{args.port}/ws/k1")
    print(f"  Auth Token: {token}")
    print(f"  Output WAV: {out_path}")
    if args.seconds:
        print(f"  Max Length: {args.seconds:.1f}s")
    print("Paste the Auth Token into the K1 Brave extension popup, then record.")
    print("=" * 68)

    app = create_k1_app(out_path=out_path, expected_token=token, max_seconds=args.seconds)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
