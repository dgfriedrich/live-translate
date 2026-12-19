"""Calibrated backlog controller measuring queue age strictly from phrase END.

Policy (reconciling live-sports immediacy with event fidelity):
  - Age < 1.2 s (1 phrase): normal translation, 1.0x TTS speed.
  - Age 1.2 s - 2.5 s: merge up to 2 adjacent pending phrases, concise translation, 1.15x speed.
  - Age 2.5 s - 3.8 s: concise translation, 1.25x max speed.
  - Age > 3.8 s: drop oldest pending NON-CRITICAL phrase so commentary snaps back to live play.
  - Critical events (golo, penalty, card, VAR, offside, substitution) are NEVER dropped.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from engine.protocols import Phrase


@dataclass(slots=True)
class BacklogDecision:
    phrase: Phrase
    concise: bool
    speed: float
    dropped_count: int
    merged_count: int
    age_s: float


class BacklogController:
    def __init__(
        self,
        *,
        normal_age_s: float = 1.2,
        merge_age_s: float = 2.5,
        hard_drop_age_s: float = 3.8,
        max_merge_phrases: int = 2,
        max_merge_words: int = 18,
        speed_normal: float = 1.0,
        speed_catchup: float = 1.15,
        speed_max: float = 1.25,
    ) -> None:
        self.normal_age_s = normal_age_s
        self.merge_age_s = merge_age_s
        self.hard_drop_age_s = hard_drop_age_s
        self.max_merge_phrases = max_merge_phrases
        self.max_merge_words = max_merge_words
        self.speed_normal = speed_normal
        self.speed_catchup = speed_catchup
        self.speed_max = speed_max
        self._queue: deque[Phrase] = deque()
        self.total_dropped = 0
        self.total_merged = 0

    def enqueue(self, phrase: Phrase) -> None:
        self._queue.append(phrase)

    def __len__(self) -> int:
        return len(self._queue)

    def pop_next(self, *, now_s: float) -> BacklogDecision | None:
        """Pop the next phrase (optionally merged) with calibrated speed/conciseness."""
        if not self._queue:
            return None

        dropped_now = 0
        # Drop stale NON-CRITICAL phrases strictly past hard_drop_age_s while keeping newest
        while len(self._queue) > 1:
            oldest = self._queue[0]
            age = max(0.0, now_s - oldest.t_end)
            if age > self.hard_drop_age_s and not oldest.is_critical:
                self._queue.popleft()
                dropped_now += 1
                self.total_dropped += 1
            else:
                break

        first = self._queue.popleft()
        age = max(0.0, now_s - first.t_end)
        merged_group = [first]

        # Gently merge up to max_merge_phrases when falling behind (or multiple queued)
        if self._queue and (age >= self.normal_age_s or len(self._queue) >= 1):
            cur_words = len(first.text.split())
            while (
                self._queue
                and len(merged_group) < self.max_merge_phrases
                and cur_words + len(self._queue[0].text.split()) <= self.max_merge_words
            ):
                nxt = self._queue.popleft()
                merged_group.append(nxt)
                cur_words += len(nxt.text.split())

        if len(merged_group) > 1:
            self.total_merged += len(merged_group) - 1
            combined = Phrase(
                text=" ".join(p.text for p in merged_group),
                t_start=merged_group[0].t_start,
                t_end=merged_group[-1].t_end,
                t_ready=merged_group[-1].t_ready,
                is_critical=any(p.is_critical for p in merged_group),
                uncertain_tokens=[u for p in merged_group for u in p.uncertain_tokens],
            )
        else:
            combined = first

        # Recompute age from end of the oldest phrase in this batch
        batch_age = max(0.0, now_s - merged_group[0].t_end)
        if batch_age < self.normal_age_s and len(merged_group) == 1:
            concise = False
            speed = self.speed_normal
        elif batch_age < self.merge_age_s:
            concise = True
            speed = self.speed_normal if batch_age < self.normal_age_s else self.speed_catchup
        else:
            concise = True
            speed = self.speed_max

        return BacklogDecision(
            phrase=combined,
            concise=concise,
            speed=speed,
            dropped_count=dropped_now,
            merged_count=len(merged_group) - 1,
            age_s=batch_age,
        )
