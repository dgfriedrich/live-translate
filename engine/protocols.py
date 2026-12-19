"""Thin structural protocols and shared data models for the live translation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(slots=True)
class PresetConfig:
    name: str
    max_duration_s: float
    max_words: int
    min_words_on_punct: int
    pause_flush_s: float


@dataclass(slots=True)
class TranscriptToken:
    """Single streamed word/token delta from ASR with stream-clock timestamp."""

    text: str
    t_start: float
    t_end: float


@dataclass(slots=True)
class Phrase:
    """A committed European Portuguese phrase ready for translation."""

    text: str
    t_start: float
    t_end: float
    t_ready: float
    is_critical: bool = False
    uncertain_tokens: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TranslationResult:
    """Translated British English text with timing telemetry."""

    source_pt: str
    english_gb: str
    skipped: bool
    t_start: float
    t_end: float
    mt_ms: float


@dataclass(slots=True)
class SpeechChunk:
    """Synthesized 24 kHz mono float32 audio ready for playback."""

    audio: np.ndarray
    sample_rate: int
    english_gb: str
    speed: float
    t_start: float
    t_end: float
    tts_ms: float


@dataclass(slots=True)
class MatchContext:
    home_team: str = ""
    away_team: str = ""
    score: str = ""
    players: list[str] = field(default_factory=list)
    coaches: list[str] = field(default_factory=list)
    extra_notes: str = ""


@runtime_checkable
class StreamingASRSession(Protocol):
    """Matches mlx_audio.stt.streaming.StreamingSession contract."""

    input_sample_rate: int
    done: bool

    def feed(self, samples: np.ndarray) -> None: ...

    def step(self, *, max_decode_tokens: int = 4) -> list[str]: ...

    def close(self) -> None: ...


@runtime_checkable
class ASRBackend(Protocol):
    def create_session(
        self,
        *,
        transcription_delay_ms: int,
        max_tokens: int,
    ) -> StreamingASRSession: ...


@runtime_checkable
class TranslatorBackend(Protocol):
    def set_match_context(self, context: MatchContext, system_prompt: str) -> None: ...

    def translate(
        self,
        phrase: Phrase,
        history: list[tuple[str, str]],
        *,
        concise: bool = False,
    ) -> TranslationResult: ...


@runtime_checkable
class TTSBackend(Protocol):
    def synthesize(self, text: str, *, speed: float = 1.0) -> SpeechChunk: ...
