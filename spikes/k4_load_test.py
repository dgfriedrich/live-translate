"""Phase 0 K4 — 15-minute sustained concurrent MLX GPU load & endurance test.

Streams a recorded PT-PT WAV clip at 1x real time (looping to reach --minutes) through the
entire single-thread MLX GPU stack (Voxtral Realtime + Qwen3 + Kokoro-82M) while recording
ASR lag, L_start/L_end latency, GPU busy ratio, session rotations, and output EN-GB WAV.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from bench.metrics import summarize_latencies
from engine.asr import RotatingStreamingASR, VoxtralMLXBackend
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
from engine.protocols import MatchContext, PresetConfig
from engine.speak import KokoroMLXSpeaker, Qwen3TTSMLXSpeaker, select_commentary_instruct
from engine.translate import QwenMLXTranslator
from spikes.k2_asr_bench import load_mono_16k


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 K4: 15-minute sustained MLX load test")
    parser.add_argument("--audio", type=Path, required=True, help="Input PT-PT WAV clip (looped to --minutes)")
    parser.add_argument("--squad", type=Path, default=None, help="Optional squad text file")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--minutes", type=float, default=15.0, help="Total run duration in minutes")
    parser.add_argument("--preset", choices=["ultra", "fast", "balanced"], default=None)
    parser.add_argument("--asr-model", default=None, help="Override ASR model ID")
    parser.add_argument("--delay-ms", type=int, default=None, help="Override ASR streaming delay ms")
    parser.add_argument("--language", default="pt-PT", help="Language hint for streaming ASR")
    parser.add_argument("--translator", default=None, help="Override translator model ID")
    parser.add_argument("--tts-backend", choices=["kokoro", "qwen3"], default="kokoro")
    parser.add_argument("--tts-model", default=None, help="Override TTS model ID")
    parser.add_argument("--tts-voice", default=None, help="Override TTS voice/speaker")
    parser.add_argument("--out-wav", type=Path, default=Path("outputs/k4_english.wav"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    preset_name = args.preset or cfg["preset"]
    preset = PresetConfig(name=preset_name, **cfg["presets"][preset_name])
    asr_model_id = args.asr_model or cfg["asr"]["model_id"]
    delay_ms = args.delay_ms if args.delay_ms is not None else cfg["asr"]["transcription_delay_ms"]
    translator_id = args.translator or cfg["translator"]["model_id"]
    tts_voice = args.tts_voice or ("Ryan" if args.tts_backend == "qwen3" else cfg["tts"]["voice"])
    tts_model_id = args.tts_model or (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit"
        if args.tts_backend == "qwen3"
        else cfg["tts"]["model_id"]
    )

    clip = load_mono_16k(args.audio, target_sr=16000)
    total_s = args.minutes * 60.0
    print(
        f"[K4] Starting {args.minutes:.1f} min load test | preset={preset_name} | "
        f"ASR={asr_model_id} ({delay_ms}ms) | MT={translator_id} | "
        f"TTS={args.tts_backend}:{tts_voice}"
    )

    ctx = (
        parse_squad_text(args.squad.read_text(encoding="utf-8"))
        if args.squad and args.squad.exists()
        else MatchContext()
    )
    glossary = load_glossary()
    sys_prompt = build_translator_system_prompt(ctx, glossary)

    executor = MLXExecutor()
    gate = SpeechGate(
        sample_rate=16000,
        rms_threshold=cfg["audio"]["vad_rms_threshold"],
        hangover_ms=cfg["audio"]["vad_silence_hangover_ms"],
    )
    asr = RotatingStreamingASR(
        VoxtralMLXBackend(asr_model_id, language=args.language),
        executor=executor,
        transcription_delay_ms=delay_ms,
        max_tokens=cfg["asr"]["max_tokens"],
        soft_rotate_after_s=cfg["asr"]["soft_rotate_after_s"],
        hard_rotate_after_s=cfg["asr"]["hard_rotate_after_s"],
    )
    resolver = NameResolver(
        [n for n in [ctx.home_team, ctx.away_team, *ctx.coaches, *ctx.players] if n]
    )
    builder = PhraseBuilder(
        preset=preset,
        critical_keywords=set(glossary.get("critical_event_keywords_pt") or []),
        protected_names=set(ctx.players),
    )
    backlog = BacklogController(**cfg["backlog"])
    translator = QwenMLXTranslator(
        model_id=translator_id,
        executor=executor,
        max_output_tokens=cfg["translator"]["max_output_tokens"],
        yield_every_n_tokens=cfg["translator"]["yield_every_n_tokens"],
    )
    speaker: KokoroMLXSpeaker | Qwen3TTSMLXSpeaker
    if args.tts_backend == "qwen3":
        speaker = Qwen3TTSMLXSpeaker(
            model_id=tts_model_id,
            speaker=tts_voice,
            trim_silence_db=cfg["tts"]["trim_silence_db"],
            executor=executor,
        )
    else:
        speaker = KokoroMLXSpeaker(
            model_id=tts_model_id,
            voice=tts_voice,
            lang_code=cfg["tts"]["lang_code"],
            trim_silence_db=cfg["tts"]["trim_silence_db"],
            lexicon=load_lexicon(),
            executor=executor,
        )

    # Preload & warm up ALL models (including one dummy Metal forward pass each)
    # before starting the real-time clock so one-time shader compilation is excluded.
    print("[K4] Preloading & compiling MLX Metal shaders (ASR + MT + TTS)...")
    asr.warmup()
    _warmup_audio = np.zeros(16000, dtype=np.float32)
    asr.feed_and_step(_warmup_audio, silence_duration_s=1.0)
    asr.close()
    asr._stream_samples_fed = 0
    asr.warmup()

    translator.load()
    translator.set_match_context(ctx, sys_prompt)
    from engine.protocols import Phrase as _WarmupPhrase

    translator.translate(
        _WarmupPhrase(text="Começa o jogo.", t_start=0.0, t_end=0.5, t_ready=0.5),
        [],
    )
    speaker.load()
    speaker.synthesize("Kick off.", speed=1.0)
    executor.reset_metrics()
    print("[K4] Warmup complete. Starting 1x real-time stream...")

    stop_worker = threading.Event()
    queue_lock = threading.Lock()
    history: list[tuple[str, str]] = []
    transcript_log: list[str] = []
    l_starts: list[float] = []
    l_ends: list[float] = []
    mt_times: list[float] = []
    tts_times: list[float] = []
    output_audio: list[np.ndarray] = []
    recent_rms_ratio = [1.0]

    t_wall_start = time.perf_counter()

    def _mt_tts_worker() -> None:
        while not stop_worker.is_set() or len(backlog) > 0:
            now_s = time.perf_counter() - t_wall_start
            with queue_lock:
                decision = backlog.pop_next(now_s=now_s)
            if decision is None:
                time.sleep(0.02)
                continue
            tr = translator.translate(decision.phrase, history, concise=decision.concise)
            mt_times.append(tr.mt_ms)
            if tr.skipped:
                continue
            history.append((decision.phrase.text, tr.english_gb))
            if len(history) > 3:
                history.pop(0)
            instruct = select_commentary_instruct(
                energy_ratio=recent_rms_ratio[0],
                text=tr.english_gb,
                is_critical=decision.phrase.is_critical,
            )
            chunk = speaker.synthesize(
                tr.english_gb,
                speed=decision.speed,
                t_start=tr.t_start,
                t_end=tr.t_end,
                instruct=instruct,
            )
            tts_times.append(chunk.tts_ms)
            play_ready_s = time.perf_counter() - t_wall_start
            l_start_val = max(0.0, play_ready_s - tr.t_start)
            l_end_val = max(0.0, play_ready_s - tr.t_end)
            l_starts.append(l_start_val)
            l_ends.append(l_end_val)
            transcript_log.append(
                f"[{play_ready_s:6.1f}s | L_end={l_end_val:.2f}s | MT={tr.mt_ms:.0f}ms | TTS={chunk.tts_ms:.0f}ms] "
                f"PT: {decision.phrase.text}  =>  EN: {tr.english_gb}"
            )
            if len(chunk.audio):
                output_audio.append(chunk.audio)

    worker = threading.Thread(target=_mt_tts_worker, daemon=True)
    worker.start()

    frame_samples = 640  # 40 ms @ 16 kHz
    frame_s = frame_samples / 16000.0
    stream_s = 0.0
    max_asr_behind_s = 0.0
    clip_pos = 0
    rms_ema = 0.03

    try:
        while stream_s < total_s:
            # Slice 40 ms frame looping cleanly over clip
            if clip_pos + frame_samples <= len(clip):
                frame = clip[clip_pos : clip_pos + frame_samples]
                clip_pos += frame_samples
            else:
                rem = clip[clip_pos:]
                need = frame_samples - len(rem)
                frame = np.concatenate([rem, clip[:need]])
                clip_pos = need

            # Pace at 1x real time
            target_wall = t_wall_start + stream_s + frame_s
            sleep_s = target_wall - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

            gated = gate.process(frame)
            if gated.is_speech and gated.rms > 1e-4:
                rms_ema = 0.96 * rms_ema + 0.04 * gated.rms
                recent_rms_ratio[0] = 0.7 * recent_rms_ratio[0] + 0.3 * (gated.rms / max(1e-4, rms_ema))
            tokens = asr.feed_and_step(gated.samples, silence_duration_s=gated.silence_duration_s)
            stream_s += frame_s
            wall_s = time.perf_counter() - t_wall_start
            max_asr_behind_s = max(max_asr_behind_s, wall_s - stream_s)

            for tok in tokens:
                for ph in builder.push(tok, now_s=wall_s):
                    res = resolver.resolve(ph.text)
                    ph.text = res.text
                    ph.uncertain_tokens.extend(res.uncertain)
                    with queue_lock:
                        backlog.enqueue(ph)

            if not gated.is_speech:
                for ph in builder.on_silence(gated.silence_duration_s, now_s=wall_s):
                    res = resolver.resolve(ph.text)
                    ph.text = res.text
                    ph.uncertain_tokens.extend(res.uncertain)
                    with queue_lock:
                        backlog.enqueue(ph)
    finally:
        for tok in asr.close():
            for ph in builder.push(tok, now_s=time.perf_counter() - t_wall_start):
                res = resolver.resolve(ph.text)
                ph.text = res.text
                ph.uncertain_tokens.extend(res.uncertain)
                with queue_lock:
                    backlog.enqueue(ph)
        for ph in builder.flush(now_s=time.perf_counter() - t_wall_start):
            res = resolver.resolve(ph.text)
            ph.text = res.text
            ph.uncertain_tokens.extend(res.uncertain)
            with queue_lock:
                backlog.enqueue(ph)
        stop_worker.set()
        worker.join(timeout=30.0)
        busy = executor.busy_ratio
        breakdown = executor.busy_breakdown()
        executor.shutdown()

    report = summarize_latencies(l_starts, l_ends, mt_times, tts_times)
    print("\n=== Phase 0 K4 Load Test Report ===")
    print(f"Phrases spoken    : {report.phrases}")
    print(f"L_start p50 / p95 : {report.l_start_p50_s:.2f}s / {report.l_start_p95_s:.2f}s")
    print(f"L_end   p50 / p95 : {report.l_end_p50_s:.2f}s / {report.l_end_p95_s:.2f}s")
    print(f"MT p50 / TTS p50  : {report.mt_p50_ms:.1f}ms / {report.tts_p50_ms:.1f}ms")
    print(f"Max ASR lag       : {max_asr_behind_s:.3f}s  (gate: <= 0.500s)")
    print(
        f"GPU busy share    : {busy * 100:.1f}%  "
        f"(ASR={breakdown['ASR'] * 100:.1f}%, MT={breakdown['TRANSLATE'] * 100:.1f}%, "
        f"TTS={breakdown['TTS'] * 100:.1f}%)  (gate: <= 70.0%)"
    )
    print(f"ASR rotations     : {asr.stats}")
    print(f"Backlog stats     : dropped={backlog.total_dropped}, merged={backlog.total_merged}")

    if output_audio:
        args.out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(args.out_wav), np.concatenate(output_audio), speaker.sample_rate)
        print(f"Saved English WAV : {args.out_wav}")
    if transcript_log:
        log_path = args.out_wav.with_suffix(".txt")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(transcript_log) + "\n", encoding="utf-8")
        print(f"Saved Transcript  : {log_path}")

    passed = max_asr_behind_s <= 0.50 and busy <= 0.70
    print(f"VERDICT           : {'PASS' if passed else 'FAIL (try Qwen3-1.7B-4bit or balanced preset)'}")


if __name__ == "__main__":
    main()
