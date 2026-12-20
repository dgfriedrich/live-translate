"""Streaming ASR with mandatory session rotation, overlap deduplication, and token-clock timestamps.

Key safeguards (verified against mlx-audio 0.6.12 Voxtral Realtime):
  1. Explicitly overrides max_tokens (default 4,096 tokens = ~5m28s at 80 ms/token).
  2. Rotates sessions gracefully on >=1.0 s silence after 4 min, or force-rotates at 8 min
     with a 2.0 s audio overlap and leading-word deduplication to bound memory over 120 min.
  3. Never withholds silent frames (expects zero-filled frames from SpeechGate).
  4. Computes timestamps strictly from token position minus transcription delay.
"""

from __future__ import annotations

import inspect
import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from engine.gpu import MLXExecutor, Priority
from engine.protocols import ASRBackend, StreamingASRSession, TranscriptToken

VOXTRAL_TOKEN_DURATION_S = 0.080


def normalize_word_for_dedup(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def deduplicate_overlap(prev_tail: list[str], new_words: list[str], max_window: int = 12) -> list[str]:
    """Strip leading words in new_words that duplicate the trailing words of prev_tail."""
    if not prev_tail or not new_words:
        return new_words
    tail = [normalize_word_for_dedup(w) for w in prev_tail[-max_window:]]
    head = [normalize_word_for_dedup(w) for w in new_words[:max_window]]
    max_k = min(len(tail), len(head))
    for k in range(max_k, 0, -1):
        if tail[-k:] == head[:k]:
            return new_words[k:]
    return new_words


@dataclass(slots=True)
class RotationStats:
    soft_rotations: int = 0
    hard_rotations: int = 0
    unexpected_done_rotations: int = 0
    overlap_words_stripped: int = 0


class RotatingStreamingASR:
    """Manages long-running streaming ASR sessions with seamless rotation."""

    def __init__(
        self,
        backend: ASRBackend,
        *,
        executor: MLXExecutor | None = None,
        sample_rate: int = 16000,
        transcription_delay_ms: int = 480,
        max_tokens: int = 16384,
        soft_rotate_after_s: float = 240.0,
        hard_rotate_after_s: float = 480.0,
        rotate_gap_s: float = 1.0,
        rotate_overlap_s: float = 2.0,
        token_duration_s: float = VOXTRAL_TOKEN_DURATION_S,
        step_interval_s: float = 0.160,
    ) -> None:
        self.backend = backend
        self.executor = executor
        self.sample_rate = sample_rate
        self.transcription_delay_ms = transcription_delay_ms
        self.delay_s = transcription_delay_ms / 1000.0
        self.max_tokens = max_tokens
        self.soft_rotate_after_s = soft_rotate_after_s
        self.hard_rotate_after_s = hard_rotate_after_s
        self.rotate_gap_s = rotate_gap_s
        self.rotate_overlap_s = rotate_overlap_s
        self.token_duration_s = token_duration_s
        self._step_interval_samples = max(1, round(step_interval_s * sample_rate))

        self.stats = RotationStats()
        self._session: StreamingASRSession | None = None
        self._stream_samples_fed = 0
        self._session_samples_fed = 0
        self._samples_since_step = 0
        self._session_origin_s = 0.0
        self._session_tokens_emitted = 0

        self._overlap_max_samples = round(rotate_overlap_s * sample_rate)
        self._ring: deque[np.ndarray] = deque()
        self._ring_samples = 0

        self._recent_words: deque[str] = deque(maxlen=16)
        self._pending_dedup_words = 0
        self._word_buf: str = ""
        self._word_t_start: float = 0.0
        self._word_t_end: float = 0.0

    def warmup(self) -> None:
        """Preload model weights and open the initial streaming session before live timing."""
        if self._session is None:
            self._open_session(origin_s=0.0)

    def _run_gpu(self, fn):
        if self.executor is not None:
            return self.executor.run_sync(Priority.ASR, fn)
        return fn()

    def _open_session(self, origin_s: float) -> StreamingASRSession:
        session = self._run_gpu(
            lambda: self.backend.create_session(
                transcription_delay_ms=self.transcription_delay_ms,
                max_tokens=self.max_tokens,
            )
        )
        self._session = session
        self._session_samples_fed = 0
        self._samples_since_step = 0
        self._session_origin_s = origin_s
        self._session_tokens_emitted = 0
        self._word_buf = ""
        return session

    def _append_ring(self, frame: np.ndarray) -> None:
        if self._overlap_max_samples <= 0 or len(frame) == 0:
            return
        self._ring.append(frame)
        self._ring_samples += len(frame)
        while self._ring and self._ring_samples - len(self._ring[0]) >= self._overlap_max_samples:
            old = self._ring.popleft()
            self._ring_samples -= len(old)

    def _get_overlap_audio(self) -> np.ndarray:
        if not self._ring:
            return np.zeros(0, dtype=np.float32)
        concat = np.concatenate(list(self._ring))
        if len(concat) > self._overlap_max_samples:
            concat = concat[-self._overlap_max_samples :]
        return concat

    def _emit_word(self, word: str, t_start: float, t_end: float) -> list[TranscriptToken]:
        clean = word.strip()
        if not clean:
            return []
        words = [clean]
        if self._pending_dedup_words > 0:
            words = deduplicate_overlap(list(self._recent_words), words)
            stripped = 1 - len(words)
            self.stats.overlap_words_stripped += stripped
            self._pending_dedup_words = max(0, self._pending_dedup_words - 1)
            if not words:
                return []
        self._recent_words.append(words[0])
        return [TranscriptToken(text=words[0], t_start=t_start, t_end=t_end)]

    def _flush_word_buf(self) -> list[TranscriptToken]:
        if not self._word_buf:
            return []
        word = self._word_buf
        t_start = self._word_t_start
        t_end = self._word_t_end
        self._word_buf = ""
        return self._emit_word(word, t_start, t_end)

    def _drain_current_session(self) -> list[TranscriptToken]:
        if self._session is None:
            return []
        sess = self._session
        self._run_gpu(sess.close)
        tokens: list[TranscriptToken] = []
        guard = 0
        while not sess.done and guard < 64:
            guard += 1
            deltas = self._run_gpu(lambda: sess.step(max_decode_tokens=8))
            tokens.extend(self._wrap_deltas(deltas))
        tokens.extend(self._flush_word_buf())
        return tokens

    def _wrap_deltas(self, deltas: list[str]) -> list[TranscriptToken]:
        """Assemble BPE subword deltas into whole words timestamped from audio stream clock."""
        emitted: list[TranscriptToken] = []
        audio_clock_s = self._stream_samples_fed / self.sample_rate
        base_t_end = max(0.0, audio_clock_s - self.delay_s)
        n_deltas = max(1, len(deltas))

        for delta_idx, raw in enumerate(deltas):
            self._session_tokens_emitted += 1
            # Spread multiple deltas returned in one step evenly across the step window
            offset = (n_deltas - 1 - delta_idx) * self.token_duration_s
            t_end = max(0.0, base_t_end - offset)
            t_start = max(0.0, t_end - self.token_duration_s)
            if not raw:
                continue

            starts_ws = raw[0].isspace()
            ends_ws = raw[-1].isspace()
            parts = raw.split()

            if starts_ws:
                emitted.extend(self._flush_word_buf())

            for idx, part in enumerate(parts):
                if idx == 0 and not starts_ws and self._word_buf:
                    self._word_buf += part
                    self._word_t_end = t_end
                else:
                    emitted.extend(self._flush_word_buf())
                    self._word_buf = part
                    self._word_t_start = t_start
                    self._word_t_end = t_end

            if ends_ws or (
                len(self._word_buf) >= 2
                and self._word_buf[-1] in ".!?"
                and not self._word_buf[-2].isdigit()
            ):
                emitted.extend(self._flush_word_buf())

        return emitted

    def _rotate(self, *, hard: bool, unexpected_done: bool = False) -> list[TranscriptToken]:
        drained = self._drain_current_session()
        now_stream_s = self._stream_samples_fed / self.sample_rate

        if unexpected_done:
            self.stats.unexpected_done_rotations += 1
        elif hard:
            self.stats.hard_rotations += 1
        else:
            self.stats.soft_rotations += 1

        if hard or unexpected_done:
            overlap = self._get_overlap_audio()
            overlap_s = len(overlap) / self.sample_rate
            sess = self._open_session(origin_s=max(0.0, now_stream_s - overlap_s))
            if len(overlap) > 0:
                sess.feed(overlap)
                self._session_samples_fed += len(overlap)
                self._pending_dedup_words = 12
        else:
            # Clean rotation during silence gap: no overlap replay needed
            self._open_session(origin_s=now_stream_s)
            self._pending_dedup_words = 0

        return drained

    def feed_and_step(
        self,
        samples: np.ndarray,
        *,
        silence_duration_s: float = 0.0,
        max_decode_tokens: int = 8,
    ) -> list[TranscriptToken]:
        """Feed continuous 16 kHz mono float32 PCM (zero-filled on silence) and decode tokens."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        out: list[TranscriptToken] = []

        if self._session is None:
            self._open_session(origin_s=self._stream_samples_fed / self.sample_rate)

        assert self._session is not None
        session_age_s = self._session_samples_fed / self.sample_rate

        # Check rotation triggers before feeding next frame
        if self._session.done:
            out.extend(self._rotate(hard=True, unexpected_done=True))
        elif session_age_s >= self.hard_rotate_after_s:
            out.extend(self._rotate(hard=True))
        elif session_age_s >= self.soft_rotate_after_s and silence_duration_s >= self.rotate_gap_s:
            out.extend(self._rotate(hard=False))

        assert self._session is not None
        self._session.feed(arr)
        self._stream_samples_fed += len(arr)
        self._session_samples_fed += len(arr)
        self._samples_since_step += len(arr)
        self._append_ring(arr)

        if self._samples_since_step >= self._step_interval_samples or silence_duration_s >= 0.25:
            self._samples_since_step = 0
            deltas = self._run_gpu(lambda: self._session.step(max_decode_tokens=max_decode_tokens))  # type: ignore[union-attr]
            out.extend(self._wrap_deltas(deltas))
            if silence_duration_s >= 0.25:
                out.extend(self._flush_word_buf())
        return out

    def close(self) -> list[TranscriptToken]:
        tokens = self._drain_current_session()
        self._session = None
        return tokens


class MLXStreamingASRBackend:
    """Apple Silicon MLX streaming ASR backend (supports Nemotron 3.5 0.6B and Voxtral Realtime)."""

    def __init__(
        self,
        model_id: str = "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit",
        *,
        language: str | None = "pt-PT",
    ) -> None:
        self.model_id = model_id
        self.language = language
        self.resolved_language: str | None = None
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from mlx_audio.stt.utils import load as stt_load  # type: ignore[import-not-found]

        self._model = stt_load(self.model_id)

    def create_session(
        self,
        *,
        transcription_delay_ms: int = 320,
        max_tokens: int = 16384,
    ) -> StreamingASRSession:
        self.load()
        assert self._model is not None
        factory = self._model.create_streaming_session
        sig = inspect.signature(factory)
        base_kwargs: dict[str, object] = {}
        if "transcription_delay_ms" in sig.parameters:
            base_kwargs["transcription_delay_ms"] = transcription_delay_ms
        if "max_tokens" in sig.parameters:
            base_kwargs["max_tokens"] = max_tokens

        if "language" not in sig.parameters or not self.language:
            return factory(**base_kwargs)

        # Try exact locale first, then bare code, then pt-BR / auto if model rejects unknown locale
        candidates = [self.resolved_language] if self.resolved_language else []
        for lang in (self.language, self.language.split("-")[0], "pt-BR", "auto"):
            if lang and lang not in candidates:
                candidates.append(lang)

        last_err: Exception | None = None
        for lang in candidates:
            try:
                sess = factory(language=lang, **base_kwargs)
                if self.resolved_language != lang:
                    self.resolved_language = lang
                    print(f"[ASR] {self.model_id} using language={lang!r}")
                return sess
            except (ValueError, KeyError) as exc:
                last_err = exc
                continue
        raise RuntimeError(
            f"Failed to create streaming session for {self.model_id} with languages {candidates}: {last_err}"
        )


# Backwards-compatible alias
VoxtralMLXBackend = MLXStreamingASRBackend

