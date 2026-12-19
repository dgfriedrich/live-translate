"""Evaluation metrics for Phase 0 kill tests (WER, squad name recall, L_start/L_end)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from engine.names import strip_accents


def normalize_for_wer(text: str) -> list[str]:
    cleaned = strip_accents(text).lower()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return [w for w in cleaned.split() if w]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard Levenshtein Word Error Rate (WER) on normalized tokens."""
    ref = normalize_for_wer(reference)
    hyp = normalize_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    # Dynamic programming edit distance (O(min(len)) space)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1] / len(ref)


def squad_name_recall(reference: str, hypothesis: str, squad_names: list[str]) -> tuple[int, int, float]:
    """Compute recall of squad surnames mentioned in reference and recovered in hypothesis."""
    ref_norm = " " + " ".join(normalize_for_wer(reference)) + " "
    hyp_norm = " " + " ".join(normalize_for_wer(hypothesis)) + " "

    targets: set[str] = set()
    for name in squad_names:
        parts = normalize_for_wer(name)
        if not parts:
            continue
        surname = parts[-1]
        if len(surname) >= 4:
            targets.add(surname)

    mentioned = 0
    recovered = 0
    for surname in sorted(targets):
        token = f" {surname} "
        ref_count = ref_norm.count(token)
        if ref_count > 0:
            mentioned += ref_count
            recovered += min(ref_count, hyp_norm.count(token))

    recall = (recovered / mentioned) if mentioned else 1.0
    return recovered, mentioned, recall


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


@dataclass(slots=True)
class LatencyReport:
    phrases: int
    l_start_p50_s: float
    l_start_p95_s: float
    l_end_p50_s: float
    l_end_p95_s: float
    mt_p50_ms: float
    tts_p50_ms: float


def summarize_latencies(
    l_starts: list[float],
    l_ends: list[float],
    mt_ms: list[float],
    tts_ms: list[float],
) -> LatencyReport:
    return LatencyReport(
        phrases=len(l_starts),
        l_start_p50_s=round(percentile(l_starts, 0.50), 2),
        l_start_p95_s=round(percentile(l_starts, 0.95), 2),
        l_end_p50_s=round(percentile(l_ends, 0.50), 2),
        l_end_p95_s=round(percentile(l_ends, 0.95), 2),
        mt_p50_ms=round(percentile(mt_ms, 0.50), 1),
        tts_p50_ms=round(percentile(tts_ms, 0.50), 1),
    )
