"""Phase 0 K2 — European Portuguese (pt-PT) ASR accuracy & crowd-hallucination benchmark.

Streams a recorded PT-PT broadcast WAV in 40 ms frames through SpeechGate -> RotatingStreamingASR
-> NameResolver and evaluates WER, squad name recall, real-time factor, and crowd hallucinations.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.metrics import squad_name_recall, word_error_rate
from engine.asr import RotatingStreamingASR, VoxtralMLXBackend
from engine.gate import SpeechGate
from engine.match.squads import parse_squad_text
from engine.names import NameResolver


def load_mono_16k(path: Path, target_sr: int = 16000) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        # Linear resampling sufficient for benchmark CLI when input is 44.1/48 kHz
        ratio = target_sr / sr
        new_len = round(len(audio) * ratio)
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 K2: European Portuguese ASR benchmark")
    parser.add_argument("--audio", type=Path, required=True, help="Input PT-PT broadcast WAV")
    parser.add_argument("--reference", type=Path, default=None, help="Optional hand-corrected transcript .txt")
    parser.add_argument("--squad", type=Path, default=None, help="Optional squad list .txt")
    parser.add_argument(
        "--model",
        default="mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit",
        help="MLX streaming ASR model ID",
    )
    parser.add_argument("--delay-ms", type=int, default=480, help="Streaming delay ms (320/560 for Nemotron, 480/960 for Voxtral)")
    parser.add_argument("--language", default="pt-PT", help="Language hint for multilingual streaming models")
    parser.add_argument("--crowd-only", action="store_true", help="Assert zero hallucinated words on crowd clip")
    parser.add_argument("--out-txt", type=Path, default=None, help="Optional path to save recognized transcript")
    args = parser.parse_args()

    audio = load_mono_16k(args.audio, target_sr=16000)
    duration_s = len(audio) / 16000.0
    print(f"[K2] Loaded {args.audio} ({duration_s:.1f}s @ 16 kHz) | model={args.model} | delay={args.delay_ms}ms")

    squad_names: list[str] = []
    if args.squad and args.squad.exists():
        ctx = parse_squad_text(args.squad.read_text(encoding="utf-8"))
        squad_names = [
            n
            for n in [ctx.home_team, ctx.away_team, *ctx.coaches, *ctx.players]
            if n
        ]
        print(f"[K2] Loaded {len(squad_names)} match entities (teams/coaches/players) for NameResolver")

    gate = SpeechGate(sample_rate=16000)
    backend = VoxtralMLXBackend(model_id=args.model, language=args.language)
    asr = RotatingStreamingASR(backend, transcription_delay_ms=args.delay_ms)
    resolver = NameResolver(squad_names)

    frame_size = 640  # 40 ms @ 16 kHz
    raw_words: list[str] = []
    t0 = time.perf_counter()

    for pos in range(0, len(audio), frame_size):
        frame = audio[pos : pos + frame_size]
        gated = gate.process(frame)
        tokens = asr.feed_and_step(gated.samples, silence_duration_s=gated.silence_duration_s)
        for tok in tokens:
            raw_words.append(tok.text)

    for tok in asr.close():
        raw_words.append(tok.text)

    elapsed_s = time.perf_counter() - t0
    raw_transcript = " ".join(raw_words).strip()
    resolved = resolver.resolve(raw_transcript)
    rtf = elapsed_s / max(1e-6, duration_s)

    print(f"\n[K2] Elapsed: {elapsed_s:.2f}s | RTF: {rtf:.3f}x | Rotations: {asr.stats}")
    print(f"[K2] NameResolver replacements: {len(resolved.replacements)}")
    for rep in resolved.replacements[:15]:
        print(f"      {rep.original} -> {rep.resolved} (score={rep.score})")

    if args.out_txt:
        args.out_txt.parent.mkdir(parents=True, exist_ok=True)
        args.out_txt.write_text(resolved.text + "\n", encoding="utf-8")
        print(f"[K2] Saved recognized transcript to {args.out_txt}")

    if args.crowd_only:
        words_invented = len(resolved.text.split())
        verdict = "PASS" if words_invented == 0 else f"FAIL ({words_invented} hallucinated words)"
        print(f"[K2] Crowd-only hallucination check: {verdict}")
        if words_invented:
            print(f"      Output: {resolved.text[:200]}")

    if args.reference and args.reference.exists():
        ref_text = args.reference.read_text(encoding="utf-8")
        wer_raw = word_error_rate(ref_text, raw_transcript)
        wer_res = word_error_rate(ref_text, resolved.text)
        rec, ment, recall = squad_name_recall(ref_text, resolved.text, squad_names)
        print(f"[K2] WER (raw)     : {wer_raw * 100:.1f}%")
        print(f"[K2] WER (resolved): {wer_res * 100:.1f}%  (gate: <= 20.0%)")
        print(f"[K2] Name recall   : {rec}/{ment} ({recall * 100:.1f}%)  (gate: >= 80.0%)")
        passed = wer_res <= 0.20 and (ment == 0 or recall >= 0.80)
        print(f"[K2] VERDICT       : {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
