"""British English Kokoro-82M MLX TTS with mandatory espeak-ng check and squad lexicon.

Key safeguards:
  1. Refuses to start if espeak-ng is missing (without it, misaki silently drops foreign
     player names like 'Gyökeres').
  2. Applies inline Kokoro/misaki phonetic overrides `[Name](/ipa/)` from lexicon.yaml.
  3. Trims leading and trailing silence from every utterance to minimize perceived lag.
  4. Provides `uv run audition-lexicon` to hear squad pronunciations before kickoff.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from engine.gpu import MLXExecutor, Priority
from engine.match.squads import DEFAULT_LEXICON_PATH, load_lexicon, parse_squad_text
from engine.protocols import SpeechChunk


def ensure_espeak_installed() -> str:
    """Verify espeak-ng (or espeak) is on PATH; raise with install instructions if absent."""
    path = shutil.which("espeak-ng") or shutil.which("espeak")
    if not path:
        raise RuntimeError(
            "espeak-ng is required for Kokoro/misaki British English phonemisation "
            "(without it, foreign player names like 'Gyökeres' are silently dropped). "
            "Install on macOS with: brew install espeak-ng"
        )
    return path


def apply_pronunciation_lexicon(text: str, overrides: dict[str, str]) -> str:
    """Rewrite known squad/club names using Kokoro/misaki inline phonetic syntax [Name](/ipa/)."""
    if not overrides or not text:
        return text
    # Sort longest names first so 'Di María' matches before 'María'
    names = sorted(overrides.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\[)\b(" + "|".join(re.escape(n) for n in names) + r")\b(?!\]\(/)" ,
        flags=re.IGNORECASE,
    )
    lower_map = {k.lower(): v for k, v in overrides.items()}

    def _repl(match: re.Match[str]) -> str:
        surface = match.group(1)
        ipa = lower_map.get(surface.lower())
        if not ipa:
            return surface
        return f"[{surface}](/{ipa}/)"

    return pattern.sub(_repl, text)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int = 24000,
    threshold_db: float = -42.0,
    pad_ms: float = 25.0,
) -> np.ndarray:
    """Trim leading and trailing silence below threshold_db, leaving a tiny pad_ms margin."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr
    thresh = 10.0 ** (threshold_db / 20.0)
    above = np.flatnonzero(np.abs(arr) >= thresh)
    if len(above) == 0:
        return np.zeros(0, dtype=np.float32)
    pad = round((pad_ms / 1000.0) * sample_rate)
    start = max(0, int(above[0]) - pad)
    end = min(len(arr), int(above[-1]) + 1 + pad)
    return arr[start:end]


def select_commentary_instruct(
    *,
    energy_ratio: float = 1.0,
    text: str = "",
    is_critical: bool = False,
) -> str:
    """Map original Portuguese broadcast vocal energy + match event into TTS delivery style."""
    if is_critical or energy_ratio >= 1.75 or "!" in text:
        return "Thrilled, high-energy football commentator raising his voice in excitement!"
    if energy_ratio >= 1.30:
        return "Excited, urgent, fast-paced live football commentator as an attack builds."
    return "Lively, engaging, energetic live football commentator calling the match."


class KokoroMLXSpeaker:
    """Kokoro-82M British English speaker running on Apple Silicon MLX."""

    def __init__(
        self,
        model_id: str = "mlx-community/Kokoro-82M-bf16",
        *,
        voice: str = "bm_george",
        lang_code: str = "b",
        sample_rate: int = 24000,
        trim_silence_db: float = -42.0,
        lexicon: dict[str, str] | None = None,
        executor: MLXExecutor | None = None,
        require_espeak: bool = True,
    ) -> None:
        self.model_id = model_id
        self.voice = voice
        self.lang_code = lang_code
        self.sample_rate = sample_rate
        self.trim_silence_db = trim_silence_db
        self.lexicon = lexicon if lexicon is not None else load_lexicon()
        self.executor = executor
        self.require_espeak = require_espeak
        self._model: Any = None

    def _run_gpu(self, fn):
        if self.executor is not None:
            return self.executor.run_sync(Priority.TTS, fn)
        return fn()

    def load(self) -> None:
        if self._model is not None:
            return
        if self.require_espeak:
            ensure_espeak_installed()
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        self._model = self._run_gpu(lambda: load_model(self.model_id))

    def synthesize(
        self,
        text: str,
        *,
        speed: float = 1.0,
        t_start: float = 0.0,
        t_end: float = 0.0,
        instruct: str | None = None,
    ) -> SpeechChunk:
        del instruct  # Kokoro does not support natural-language emotion instructions
        self.load()
        t0 = time.perf_counter()
        phonetic_text = apply_pronunciation_lexicon(text, self.lexicon)

        def _gen() -> np.ndarray:
            chunks: list[np.ndarray] = []
            for res in self._model.generate(
                text=phonetic_text,
                voice=self.voice,
                speed=speed,
                lang_code=self.lang_code,
            ):
                audio = getattr(res, "audio", res)
                chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(chunks)

        raw_audio = self._run_gpu(_gen)
        trimmed = trim_silence(raw_audio, sample_rate=self.sample_rate, threshold_db=self.trim_silence_db)
        tts_ms = (time.perf_counter() - t0) * 1000.0
        return SpeechChunk(
            audio=trimmed,
            sample_rate=self.sample_rate,
            english_gb=text,
            speed=speed,
            t_start=t_start,
            t_end=t_end,
            tts_ms=round(tts_ms, 1),
        )


class Qwen3TTSMLXSpeaker:
    """Expressive Qwen3-TTS CustomVoice speaker with live emotion/energy control on MLX."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        *,
        speaker: str = "Ryan",
        language: str = "English",
        sample_rate: int = 24000,
        trim_silence_db: float = -42.0,
        executor: MLXExecutor | None = None,
    ) -> None:
        self.model_id = model_id
        self.speaker = speaker
        self.language = language
        self.sample_rate = sample_rate
        self.trim_silence_db = trim_silence_db
        self.executor = executor
        self._model: Any = None

    def _run_gpu(self, fn):
        if self.executor is not None:
            return self.executor.run_sync(Priority.TTS, fn)
        return fn()

    def load(self) -> None:
        if self._model is not None:
            return
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        self._model = self._run_gpu(lambda: load_model(self.model_id))
        sr = getattr(self._model, "sample_rate", None)
        if isinstance(sr, int) and sr > 0:
            self.sample_rate = sr

    def synthesize(
        self,
        text: str,
        *,
        speed: float = 1.0,
        t_start: float = 0.0,
        t_end: float = 0.0,
        instruct: str | None = None,
    ) -> SpeechChunk:
        del speed  # Qwen3-TTS pacing is controlled via natural-language instruct
        self.load()
        t0 = time.perf_counter()
        style = instruct or select_commentary_instruct(text=text)

        def _gen() -> np.ndarray:
            chunks: list[np.ndarray] = []
            gen_fn = getattr(self._model, "generate_custom_voice", None)
            if gen_fn is not None:
                results = gen_fn(
                    text=text,
                    speaker=self.speaker,
                    language=self.language,
                    instruct=style,
                )
            else:
                results = self._model.generate(
                    text=text,
                    voice=self.speaker,
                    instruct=style,
                )
            for res in results:
                audio = getattr(res, "audio", res)
                chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(chunks)

        raw_audio = self._run_gpu(_gen)
        trimmed = trim_silence(raw_audio, sample_rate=self.sample_rate, threshold_db=self.trim_silence_db)
        tts_ms = (time.perf_counter() - t0) * 1000.0
        return SpeechChunk(
            audio=trimmed,
            sample_rate=self.sample_rate,
            english_gb=text,
            speed=1.0,
            t_start=t_start,
            t_end=t_end,
            tts_ms=round(tts_ms, 1),
        )


def audition_cli() -> None:
    """CLI to audition Kokoro British English pronunciation of squad player names."""
    parser = argparse.ArgumentParser(description="Audition squad player pronunciations with Kokoro MLX")
    parser.add_argument("--squad", type=Path, default=None, help="Optional squad text file")
    parser.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON_PATH, help="lexicon.yaml path")
    parser.add_argument("--voice", default="bm_george", help="Kokoro voice (bm_george, bm_fable, bf_emma)")
    parser.add_argument("--out", type=Path, default=Path("outputs/lexicon_audition.wav"))
    parser.add_argument("--play", action="store_true", help="Play WAV immediately via macOS afplay")
    args = parser.parse_args()

    lexicon = load_lexicon(args.lexicon)
    if args.squad and args.squad.exists():
        ctx = parse_squad_text(args.squad.read_text(encoding="utf-8"))
        names = ctx.players
    else:
        names = list(lexicon.keys())

    if not names:
        print("No player names found to audition.")
        sys.exit(1)

    speaker = KokoroMLXSpeaker(voice=args.voice, lexicon=lexicon)
    speaker.load()

    pause = np.zeros(int(0.35 * speaker.sample_rate), dtype=np.float32)
    segments: list[np.ndarray] = []
    for name in names:
        sentence = f"{name} shoots on target."
        chunk = speaker.synthesize(sentence)
        print(f"  {name:20s} -> {apply_pronunciation_lexicon(name, lexicon)} ({chunk.tts_ms} ms)")
        segments.append(chunk.audio)
        segments.append(pause)

    import soundfile as sf

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), np.concatenate(segments), speaker.sample_rate)
    print(f"\nSaved audition audio to {args.out}")
    if args.play and shutil.which("afplay"):
        subprocess.run(["afplay", str(args.out)], check=False)
