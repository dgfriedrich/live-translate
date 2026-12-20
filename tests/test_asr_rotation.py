"""Tests for SpeechGate zero-filling and RotatingStreamingASR session rotation."""

from __future__ import annotations

import numpy as np

from engine.asr import RotatingStreamingASR, deduplicate_overlap
from engine.gate import SpeechGate


class FakeStreamingSession:
    """Deterministic streaming ASR session simulating 80 ms/token and optional token cap."""

    def __init__(self, *, max_tokens: int, word_stream: list[str], sample_rate: int = 16000) -> None:
        self.input_sample_rate = sample_rate
        self.max_tokens = max_tokens
        self._words = word_stream
        self._samples_fed = 0
        self._tokens_emitted = 0
        self._closed = False
        self.done = False

    def feed(self, samples: np.ndarray) -> None:
        self._samples_fed += len(samples)

    def step(self, *, max_decode_tokens: int = 4) -> list[str]:
        if self.done:
            return []
        avail_tokens = int(self._samples_fed / (self.input_sample_rate * 0.080))
        to_emit = min(max_decode_tokens, avail_tokens - self._tokens_emitted)
        out: list[str] = []
        for _ in range(max(0, to_emit)):
            if self._tokens_emitted >= self.max_tokens:
                self.done = True
                break
            word = self._words[self._tokens_emitted % len(self._words)]
            self._tokens_emitted += 1
            out.append(word)
            if self._tokens_emitted >= self.max_tokens:
                self.done = True
                break
        if self._closed and self._tokens_emitted >= avail_tokens:
            self.done = True
        return out

    def close(self) -> None:
        self._closed = True


class FakeASRBackend:
    def __init__(self, *, forced_cap: int | None = None, words: list[str] | None = None) -> None:
        self.forced_cap = forced_cap
        self.words = words or ["bola", "na", "area", "remate"]
        self.created_sessions: list[dict[str, int]] = []

    def create_session(self, *, transcription_delay_ms: int, max_tokens: int) -> FakeStreamingSession:
        self.created_sessions.append(
            {"transcription_delay_ms": transcription_delay_ms, "max_tokens": max_tokens}
        )
        cap = self.forced_cap if self.forced_cap is not None else max_tokens
        return FakeStreamingSession(max_tokens=cap, word_stream=self.words)


def test_speech_gate_zero_fills_silence_without_dropping_frames() -> None:
    gate = SpeechGate(sample_rate=16000, rms_threshold=0.01, hangover_ms=80.0)
    speech = np.full(640, 0.1, dtype=np.float32)  # 40 ms
    quiet = np.full(640, 0.001, dtype=np.float32)

    r1 = gate.process(speech)
    assert r1.is_speech is True
    assert len(r1.samples) == 640

    # First two quiet frames stay within 80 ms hangover
    assert gate.process(quiet).is_speech is True
    assert gate.process(quiet).is_speech is True

    # Third quiet frame crosses hangover -> zero-filled with exact same length
    r4 = gate.process(quiet)
    assert r4.is_speech is False
    assert len(r4.samples) == 640
    assert float(np.max(np.abs(r4.samples))) == 0.0
    assert r4.silence_duration_s == 0.04


def test_deduplicate_overlap_strips_matching_prefix() -> None:
    prev = ["grande", "passe", "para", "Gyökeres", "na", "área"]
    nxt = ["Gyökeres", "na", "área", "remate", "forte"]
    assert deduplicate_overlap(prev, nxt) == ["remate", "forte"]


def test_asr_soft_and_hard_rotation_and_unexpected_cap_recovery() -> None:
    # Simulate a backend that stops early after 10 tokens (like the 4,096 token bug)
    backend = FakeASRBackend(forced_cap=10, words=[" passe", " cruzamento", " remate", " defesa"])
    asr = RotatingStreamingASR(
        backend,
        sample_rate=16000,
        transcription_delay_ms=480,
        max_tokens=16384,
        soft_rotate_after_s=1.2,
        hard_rotate_after_s=2.0,
        rotate_gap_s=0.5,
        rotate_overlap_s=0.32,
    )

    frame = np.zeros(1280, dtype=np.float32)  # 80 ms
    all_tokens = []
    # Feed 4 seconds (50 frames of 80 ms) -> must trigger rotations and never halt
    for idx in range(50):
        silence_s = 0.6 if idx == 20 else 0.0
        all_tokens.extend(asr.feed_and_step(frame, silence_duration_s=silence_s))
    all_tokens.extend(asr.close())

    assert len(backend.created_sessions) >= 3
    assert backend.created_sessions[0]["max_tokens"] == 16384
    assert len(all_tokens) >= 20
    # Timestamps should be non-negative and derived from token positions
    assert all(tok.t_start >= 0.0 and tok.t_end >= tok.t_start for tok in all_tokens)


def test_bpe_subword_assembly_preserves_whole_words_and_punctuation() -> None:
    deltas = [
        "extraordin", "ário", " porque", " a", " equip", "a",
        " contra", "-", "ata", "que", " Leipzig", ".", " T", "ính", "amos",
        " Gui", "ra", "ci", ".",
    ]
    backend = FakeASRBackend(words=deltas)
    asr = RotatingStreamingASR(backend, sample_rate=16000, transcription_delay_ms=480)
    frame = np.zeros(1280, dtype=np.float32)  # 80 ms per token
    tokens = []
    for _ in range(len(deltas)):
        tokens.extend(asr.feed_and_step(frame))
    tokens.extend(asr.close())

    assembled = " ".join(t.text for t in tokens)
    assert assembled == "extraordinário porque a equipa contra-ataque Leipzig. Tínhamos Guiraci."

