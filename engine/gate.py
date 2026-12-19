"""Speech gate that suppresses stadium noise without ever dropping audio frames.

Causal streaming ASR models like Voxtral advance one token per 80 ms of input audio.
Dropping silent frames stalls pending trailing words and drifts timestamps. This gate
therefore replaces non-speech frames with equal-length zeros while tracking silence gaps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class GateFrameResult:
    samples: np.ndarray
    is_speech: bool
    silence_duration_s: float
    rms: float


class SpeechGate:
    """RMS + hangover speech gate that zero-fills non-speech frames."""

    def __init__(
        self,
        sample_rate: int = 16000,
        rms_threshold: float = 0.008,
        hangover_ms: float = 300.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self.hangover_s = hangover_ms / 1000.0
        self._since_speech_s = 0.0
        self._silence_run_s = 0.0

    def process(self, frame: np.ndarray) -> GateFrameResult:
        """Process a mono float32 frame; returns speech frame or equal-length zeros."""
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        frame_dur_s = len(arr) / self.sample_rate if len(arr) else 0.0
        rms = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0

        if rms >= self.rms_threshold:
            self._since_speech_s = 0.0
            self._silence_run_s = 0.0
            return GateFrameResult(
                samples=arr.copy(),
                is_speech=True,
                silence_duration_s=0.0,
                rms=rms,
            )

        self._since_speech_s += frame_dur_s
        if self._since_speech_s <= self.hangover_s:
            # Keep trailing consonant / word release intact during hangover
            return GateFrameResult(
                samples=arr.copy(),
                is_speech=True,
                silence_duration_s=0.0,
                rms=rms,
            )

        self._silence_run_s += frame_dur_s
        return GateFrameResult(
            samples=np.zeros_like(arr, dtype=np.float32),
            is_speech=False,
            silence_duration_s=self._silence_run_s,
            rms=rms,
        )

    def reset(self) -> None:
        self._since_speech_s = 0.0
        self._silence_run_s = 0.0
