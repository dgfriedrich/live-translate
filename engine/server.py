"""Authenticated local FastAPI WebSocket server (`uv run live-serve`) for Brave extension.

Security:
  - Binds strictly to 127.0.0.1:8765.
  - Enforces `Origin: chrome-extension://...` and constant-time random auth token on WebSocket
    and mutating HTTP endpoints so arbitrary websites cannot access the local engine.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import secrets
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from engine.match.squads import ESPN_LEAGUES, fetch_espn_lineup, fetch_espn_matches
from engine.pipeline import EngineRuntime, LiveOutputPacket, LiveTranslationSession
from spikes.k1_recorder_server import validate_ws_request


class ContextUpdateRequest(BaseModel):
    squad_text: str | None = None
    espn_event_id: str | None = None
    league: str = "por.1"


def _verify_http_token(request: Request, expected_token: str) -> None:
    token = request.headers.get("x-auth-token") or request.query_params.get("token")
    if not token or not secrets.compare_digest(token, expected_token):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid auth token")


def create_live_app(runtime: EngineRuntime, expected_token: str) -> FastAPI:
    app = FastAPI(title="Live Football Audio Translator (PT-PT -> EN-GB)")
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^chrome-extension://.*$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    active_sessions: set[LiveTranslationSession] = set()

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ready": runtime.ready,
            "asr": runtime.config["asr"]["model_id"],
            "translator": runtime.config["translator"]["model_id"],
            "tts": runtime.config["tts"]["model_id"],
            "voice": runtime.voice,
            "preset": runtime.default_preset,
            "gpu_pct": round(runtime.executor.busy_ratio * 100.0, 1),
            "home_team": runtime.context.home_team,
            "away_team": runtime.context.away_team,
            "squad_count": len(runtime.context.players),
        }

    @app.get("/api/matches")
    async def list_matches(
        request: Request,
        league: str = Query(default="por.1"),
    ) -> dict[str, Any]:
        _verify_http_token(request, expected_token)
        slug = ESPN_LEAGUES.get(league, league)
        try:
            matches = await asyncio.to_thread(fetch_espn_matches, slug)
            return {"league": slug, "matches": matches, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"league": slug, "matches": [], "error": str(exc)}

    @app.post("/api/context")
    async def update_context(request: Request, payload: ContextUpdateRequest) -> dict[str, Any]:
        _verify_http_token(request, expected_token)
        if payload.espn_event_id:
            slug = ESPN_LEAGUES.get(payload.league, payload.league)
            try:
                ctx = await asyncio.to_thread(fetch_espn_lineup, payload.espn_event_id, slug)
                await asyncio.to_thread(runtime.set_match_context, ctx)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"ESPN lineup fetch failed: {exc}") from exc
        elif payload.squad_text is not None:
            await asyncio.to_thread(runtime.set_squad_text, payload.squad_text)
        else:
            raise HTTPException(status_code=400, detail="Provide squad_text or espn_event_id")

        for sess in list(active_sessions):
            sess.refresh_entities()

        return {
            "ok": True,
            "home_team": runtime.context.home_team,
            "away_team": runtime.context.away_team,
            "squad_count": len(runtime.context.players),
            "players_preview": runtime.context.players[:10],
        }

    @app.websocket("/ws/translate")
    async def ws_translate(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        token = ws.query_params.get("token")
        ok, reason = validate_ws_request(
            origin,
            token,
            expected_token,
            allowed_origin_prefix=runtime.config["server"].get(
                "allowed_origin_prefix", "chrome-extension://"
            ),
        )
        if not ok:
            print(f"[LIVE] {reason} (origin={origin!r})")
            await ws.close(code=status.WS_1008_POLICY_VIOLATION, reason=reason)
            return

        preset = ws.query_params.get("preset") or runtime.default_preset
        voice = ws.query_params.get("voice") or runtime.voice

        await ws.accept()
        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[LiveOutputPacket | None] = asyncio.Queue(maxsize=32)
        session = LiveTranslationSession(
            runtime,
            loop,
            out_queue,
            preset_name=preset,
            voice=voice,
        )
        active_sessions.add(session)
        print(f"[LIVE] Connected {origin} | preset={session.preset.name} | voice={runtime.voice}")

        await ws.send_text(
            json.dumps(
                {
                    "type": "ready",
                    "preset": session.preset.name,
                    "voice": runtime.voice,
                    "sample_rate": runtime.config["audio"]["output_sample_rate"],
                }
            )
        )

        async def _sender() -> None:
            while True:
                pkt = await out_queue.get()
                if pkt is None:
                    break
                await ws.send_text(json.dumps(pkt.telemetry))
                await ws.send_bytes(pkt.pcm24_bytes)

        sender_task = asyncio.create_task(_sender())
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    await asyncio.to_thread(session.feed_pcm16, msg["bytes"])
                elif msg.get("text"):
                    try:
                        cmd = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        continue
                    ctype = cmd.get("type")
                    if ctype == "stop":
                        break
                    if ctype == "set_preset" and cmd.get("preset"):
                        applied = session.set_preset(str(cmd["preset"]))
                        await ws.send_text(json.dumps({"type": "ack", "preset": applied}))
                    elif ctype == "set_voice" and cmd.get("voice"):
                        applied_v = runtime.set_voice(str(cmd["voice"]))
                        await ws.send_text(json.dumps({"type": "ack", "voice": applied_v}))
        except WebSocketDisconnect:
            pass
        finally:
            active_sessions.discard(session)
            session.close()
            sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sender_task
            print(
                f"[LIVE] Disconnected | dropped={session.backlog.total_dropped} | "
                f"rotations={session.asr.stats}"
            )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Live PT-PT -> EN-GB football translation server")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--squad", type=Path, default=None, help="Optional initial squad .txt file")
    parser.add_argument("--host", default=None, help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 8765)")
    parser.add_argument("--token", default=None, help="Optional fixed auth token")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip Metal shader warmup on start")
    args = parser.parse_args()

    runtime = EngineRuntime.from_config_path(args.config)
    if args.squad and args.squad.exists():
        ctx = runtime.set_squad_text(args.squad.read_text(encoding="utf-8"))
        print(f"[LIVE] Loaded squad: {ctx.home_team} vs {ctx.away_team} ({len(ctx.players)} players)")

    host = args.host or runtime.config["server"]["host"]
    port = args.port or int(runtime.config["server"]["port"])
    token = args.token or secrets.token_urlsafe(16)

    if not args.skip_warmup:
        print("[LIVE] Preloading ASR, Qwen3-4B, and Kokoro-82M & compiling MLX Metal shaders...")
        runtime.warmup()

    print("=" * 72)
    print("Live Football Audio Translator (PT-PT -> EN-GB) — READY")
    print(f"  Server     : http://{host}:{port}")
    print(f"  WebSocket  : ws://{host}:{port}/ws/translate")
    print(f"  Auth Token : {token}")
    print(f"  ASR        : {runtime.config['asr']['model_id']} ({runtime.config['asr']['transcription_delay_ms']}ms)")
    print(f"  Translator : {runtime.config['translator']['model_id']}")
    print(f"  Voice      : Kokoro {runtime.voice} (en-GB)")
    print("Paste the Auth Token into the Brave extension popup and click Start!")
    print("=" * 72)

    app = create_live_app(runtime=runtime, expected_token=token)
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    main()
