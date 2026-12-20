"""Live streaming session pipeline & shared MLX runtime for real-time Brave tab translation."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from engine.asr import MLXStreamingASRBackend, RotatingStreamingASR
from engine.backlog import BacklogController
from engine.gate import SpeechGate
from engine.gpu import MLXExecutor
from engine.match.squads import (
    build_translator_system_prompt,
    load_glossary,
    load_lexicon,
    parse_squad_text,
)
from engine.names import NameResolver
from engine.phrases import PhraseBuilder
from engine.protocols import (
    ASRBackend,
    MatchContext,
    Phrase,
    PresetConfig,
    TranslatorBackend,
    TTSBackend,
)
from engine.speak import KokoroMLXSpeaker
from engine.translate import QwenMLXTranslator


def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


@dataclass(slots=True)
class LiveOutputPacket:
    pcm24_bytes: bytes
    telemetry: dict[str, Any]


class EngineRuntime:
    """Holds preloaded, Metal-warmed singleton models shared across live WebSocket sessions."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        executor: MLXExecutor | None = None,
        asr_backend: ASRBackend | None = None,
        translator: TranslatorBackend | None = None,
        speaker: TTSBackend | None = None,
    ) -> None:
        self.config = config
        self.glossary = load_glossary()
        self.lexicon = load_lexicon()
        self.context = MatchContext()
        self.presets: dict[str, PresetConfig] = {
            name: PresetConfig(name=name, **vals)
            for name, vals in config["presets"].items()
        }
        self.default_preset: str = config.get("preset", "fast")
        self.voice: str = config["tts"].get("voice", "bm_george")

        self.executor = executor or MLXExecutor()
        self.asr_backend: ASRBackend = asr_backend or MLXStreamingASRBackend(
            model_id=config["asr"]["model_id"],
            language=config["asr"].get("language", "pt-PT"),
        )
        self.translator: TranslatorBackend = translator or QwenMLXTranslator(
            model_id=config["translator"]["model_id"],
            executor=self.executor,
            max_output_tokens=config["translator"].get("max_output_tokens", 32),
            yield_every_n_tokens=config["translator"].get("yield_every_n_tokens", 4),
        )
        self.speaker: TTSBackend = speaker or KokoroMLXSpeaker(
            model_id=config["tts"]["model_id"],
            voice=self.voice,
            lang_code=config["tts"].get("lang_code", "b"),
            trim_silence_db=config["tts"].get("trim_silence_db", -42.0),
            lexicon=self.lexicon,
            executor=self.executor,
        )
        self.ready = False
        self._ctx_lock = threading.Lock()
        self._apply_match_context_unlocked(self.context)

    @classmethod
    def from_config_path(cls, path: Path = Path("config.yaml")) -> EngineRuntime:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(cfg)

    def _apply_match_context_unlocked(self, ctx: MatchContext) -> None:
        self.context = ctx
        sys_prompt = build_translator_system_prompt(ctx, self.glossary)
        self.translator.set_match_context(ctx, sys_prompt)

    def set_match_context(self, ctx: MatchContext) -> MatchContext:
        with self._ctx_lock:
            self._apply_match_context_unlocked(ctx)
        return self.context

    def set_squad_text(self, squad_text: str) -> MatchContext:
        ctx = parse_squad_text(squad_text)
        return self.set_match_context(ctx)

    def set_voice(self, voice: str) -> str:
        if hasattr(self.speaker, "voice"):
            self.speaker.voice = voice
        self.voice = voice
        return self.voice

    def entity_names(self) -> list[str]:
        with self._ctx_lock:
            ctx = self.context
            return [
                n
                for n in [ctx.home_team, ctx.away_team, *ctx.coaches, *ctx.players]
                if n
            ]

    def warmup(self) -> None:
        """Preload weights and compile MLX Metal shaders once on server startup."""
        asr_cfg = self.config["asr"]
        tmp_asr = RotatingStreamingASR(
            self.asr_backend,
            executor=self.executor,
            transcription_delay_ms=asr_cfg["transcription_delay_ms"],
            max_tokens=asr_cfg["max_tokens"],
        )
        tmp_asr.warmup()
        tmp_asr.feed_and_step(np.zeros(16000, dtype=np.float32), silence_duration_s=1.0)
        tmp_asr.close()

        if hasattr(self.translator, "load"):
            self.translator.load()
        with self._ctx_lock:
            self._apply_match_context_unlocked(self.context)
        self.translator.translate(
            Phrase(text="Começa o jogo.", t_start=0.0, t_end=0.5, t_ready=0.5),
            [],
        )

        if hasattr(self.speaker, "load"):
            self.speaker.load()
        self.speaker.synthesize("Kick off.", speed=1.0)

        self.executor.reset_metrics()
        self.ready = True

    def shutdown(self) -> None:
        self.executor.shutdown()


class LiveTranslationSession:
    """Per-connection streaming translation pipeline for a single Brave tab."""

    def __init__(
        self,
        runtime: EngineRuntime,
        loop: asyncio.AbstractEventLoop,
        out_queue: asyncio.Queue[LiveOutputPacket | None],
        *,
        preset_name: str | None = None,
        voice: str | None = None,
    ) -> None:
        self.runtime = runtime
        self.loop = loop
        self.out_queue = out_queue

        chosen_preset = preset_name if preset_name in runtime.presets else runtime.default_preset
        self.preset = runtime.presets[chosen_preset]
        if voice:
            runtime.set_voice(voice)

        audio_cfg = runtime.config["audio"]
        asr_cfg = runtime.config["asr"]

        self.gate = SpeechGate(
            sample_rate=audio_cfg["input_sample_rate"],
            rms_threshold=audio_cfg["vad_rms_threshold"],
            hangover_ms=audio_cfg["vad_silence_hangover_ms"],
        )
        self.asr = RotatingStreamingASR(
            runtime.asr_backend,
            executor=runtime.executor,
            sample_rate=audio_cfg["input_sample_rate"],
            transcription_delay_ms=asr_cfg["transcription_delay_ms"],
            max_tokens=asr_cfg["max_tokens"],
            soft_rotate_after_s=asr_cfg["soft_rotate_after_s"],
            hard_rotate_after_s=asr_cfg["hard_rotate_after_s"],
            rotate_gap_s=asr_cfg["rotate_gap_s"],
            rotate_overlap_s=asr_cfg["rotate_overlap_s"],
        )
        self.asr.warmup()

        entities = runtime.entity_names()
        self.resolver = NameResolver(entities)
        self.builder = PhraseBuilder(
            preset=self.preset,
            critical_keywords=set(runtime.glossary.get("critical_event_keywords_pt") or []),
            protected_names=set(entities),
        )
        self.backlog = BacklogController(**runtime.config["backlog"])

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sample_rate = float(audio_cfg["input_sample_rate"])
        self._samples_fed = 0
        self._last_feed_wall: float | None = None
        self._history: list[tuple[str, str]] = []
        self._worker = threading.Thread(target=self._run_mt_tts_loop, daemon=True)
        self._worker.start()

    def _current_stream_now_s(self) -> float:
        """Return current time on the ASR audio-stream clock (advances with wall clock between frames)."""
        base = self._samples_fed / self._sample_rate
        if self._last_feed_wall is None:
            return base
        return base + max(0.0, time.perf_counter() - self._last_feed_wall)

    def _put_packet_threadsafe(self, packet: LiveOutputPacket | None) -> None:
        def _enqueue() -> None:
            if packet is None:
                while self.out_queue.full():
                    try:
                        self.out_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                try:
                    self.out_queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass
                return
            if self.out_queue.full():
                try:
                    self.out_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self.out_queue.put_nowait(packet)
            except asyncio.QueueFull:
                pass

        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(_enqueue)

    def set_preset(self, preset_name: str) -> str:
        if preset_name in self.runtime.presets:
            self.preset = self.runtime.presets[preset_name]
            self.builder.preset = self.preset
        return self.preset.name

    def refresh_entities(self) -> None:
        entities = self.runtime.entity_names()
        self.resolver.set_squad(entities)

    def _enqueue_phrase(self, ph: Phrase) -> None:
        res = self.resolver.resolve(ph.text)
        ph.text = res.text
        ph.uncertain_tokens.extend(res.uncertain)
        with self._lock:
            self.backlog.enqueue(ph)

    def feed_pcm16(self, pcm_bytes: bytes) -> None:
        """Process one incoming 16 kHz mono Int16 PCM frame from Brave."""
        if self._stop_event.is_set() or not pcm_bytes:
            return
        samples = pcm16_bytes_to_float32(pcm_bytes)
        if len(samples) == 0:
            return
        gated = self.gate.process(samples)
        tokens = self.asr.feed_and_step(
            gated.samples,
            silence_duration_s=gated.silence_duration_s,
        )
        self._samples_fed += len(samples)
        self._last_feed_wall = time.perf_counter()
        now_s = self._samples_fed / self._sample_rate

        for tok in tokens:
            for ph in self.builder.push(tok, now_s=now_s):
                self._enqueue_phrase(ph)

        if not gated.is_speech:
            for ph in self.builder.on_silence(gated.silence_duration_s, now_s=now_s):
                self._enqueue_phrase(ph)

    def _run_mt_tts_loop(self) -> None:
        while not self._stop_event.is_set():
            now_s = self._current_stream_now_s()
            with self._lock:
                decision = self.backlog.pop_next(now_s=now_s)
            if decision is None:
                time.sleep(0.015)
                continue

            tr = self.runtime.translator.translate(
                decision.phrase,
                self._history,
                concise=decision.concise,
            )
            if tr.skipped or not tr.english_gb:
                continue

            self._history.append((decision.phrase.text, tr.english_gb))
            if len(self._history) > 3:
                self._history.pop(0)

            chunk = self.runtime.speaker.synthesize(
                tr.english_gb,
                speed=decision.speed,
            )
            pcm24 = float32_to_pcm16_bytes(chunk.audio)
            if not pcm24:
                continue

            ready_s = self._current_stream_now_s()
            l_start_ms = round(max(0.0, ready_s - tr.t_start) * 1000.0)
            l_end_ms = round(max(0.0, ready_s - tr.t_end) * 1000.0)
            telemetry = {
                "type": "telemetry",
                "l_start_ms": l_start_ms,
                "l_end_ms": l_end_ms,
                "mt_ms": round(tr.mt_ms),
                "tts_ms": round(chunk.tts_ms),
                "speed": round(decision.speed, 2),
                "gpu_pct": round(self.runtime.executor.busy_ratio * 100.0, 1),
                "dropped": self.backlog.total_dropped,
                "preset": self.preset.name,
                "voice": self.runtime.voice,
                "pt": decision.phrase.text,
                "en": tr.english_gb,
            }
            packet = LiveOutputPacket(pcm24_bytes=pcm24, telemetry=telemetry)
            self._put_packet_threadsafe(packet)

    def close(self) -> None:
        self._stop_event.set()
        with contextlib.suppress(Exception):
            self.asr.close()
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)
        self._put_packet_threadsafe(None)
