"""Deterministic phrase builder for streaming PT-PT commentary.

Closes a phrase at the first of:
  1. Clause punctuation, once word count >= preset.min_words_on_punct
  2. Acoustic pause >= preset.pause_flush_s
  3. Preset word or duration ceiling, cut at the last safe linguistic boundary
     (never splitting inside a scoreline or trailing Portuguese preposition/article).
"""

from __future__ import annotations

import re

from engine.protocols import Phrase, PresetConfig, TranscriptToken

# Portuguese function words that should NOT end a cut phrase if avoidable
UNSAFE_TRAILING_WORDS = frozenset(
    {
        "a", "à", "ao", "aos", "as", "às", "o", "os", "um", "uma", "uns", "umas",
        "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
        "por", "pelo", "pela", "pelos", "pelas", "para", "com", "sem", "sob", "sobre",
        "e", "ou", "mas", "que", "se", "não", "muito",
    }
)

CLAUSE_PUNCT_RE = re.compile(r"[.,!?;:…]$")
SCORELINE_RE = re.compile(r"^\d+[-–]\d+$")


def is_critical_text(text: str, keywords: set[str] | frozenset[str]) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in keywords)


class PhraseBuilder:
    """Accumulates streamed ASR tokens and emits clean phrases under a latency preset."""

    def __init__(
        self,
        preset: PresetConfig,
        critical_keywords: set[str] | frozenset[str] | None = None,
        protected_names: set[str] | None = None,
    ) -> None:
        self.preset = preset
        self.critical_keywords = frozenset(
            kw.lower()
            for kw in (
                critical_keywords
                or {
                    "golo", "autogolo", "penálti", "penalti", "grande penalidade",
                    "cartão", "cartao", "vermelho", "amarelo", "expulsão", "expulso",
                    "var", "fora de jogo", "substituição", "anulado",
                }
            )
        )
        self.protected_first_names = {
            n.split()[0].lower() for n in (protected_names or set()) if len(n.split()) >= 2
        }
        self._buf: list[TranscriptToken] = []

    def push(self, token: TranscriptToken, *, now_s: float) -> list[Phrase]:
        """Add a word/token and return 0 or 1 newly committed phrases."""
        clean = token.text.strip()
        if not clean:
            return []

        # Split multi-word deltas into individual words with interpolated timestamps
        words = clean.split()
        if len(words) == 1:
            self._buf.append(TranscriptToken(text=words[0], t_start=token.t_start, t_end=token.t_end))
        else:
            dur = max(0.0, token.t_end - token.t_start)
            step = dur / len(words)
            for idx, w in enumerate(words):
                self._buf.append(
                    TranscriptToken(
                        text=w,
                        t_start=token.t_start + idx * step,
                        t_end=token.t_start + (idx + 1) * step,
                    )
                )

        return self._maybe_flush(now_s=now_s)

    def on_silence(self, silence_duration_s: float, *, now_s: float) -> list[Phrase]:
        """Flush buffered phrase when a natural acoustic pause exceeds preset threshold."""
        if not self._buf:
            return []
        if silence_duration_s >= self.preset.pause_flush_s:
            return [self._emit_all(now_s=now_s)]
        return []

    def flush(self, *, now_s: float) -> list[Phrase]:
        """Force-flush remaining tokens (e.g., at end of stream)."""
        if not self._buf:
            return []
        return [self._emit_all(now_s=now_s)]

    def _maybe_flush(self, *, now_s: float) -> list[Phrase]:
        if not self._buf:
            return []
        n = len(self._buf)
        dur = self._buf[-1].t_end - self._buf[0].t_start
        last_word = self._buf[-1].text

        # 1. Clause punctuation with min-word guard
        if CLAUSE_PUNCT_RE.search(last_word) and n >= self.preset.min_words_on_punct:
            return [self._emit_all(now_s=now_s)]

        # 2. Word or duration ceiling -> cut at last safe linguistic boundary
        if n >= self.preset.max_words or dur >= self.preset.max_duration_s:
            cut_idx = self._find_safe_cut_index()
            if cut_idx > 0:
                return [self._emit_slice(cut_idx, now_s=now_s)]

        return []

    def _find_safe_cut_index(self) -> int:
        """Choose cut index (number of tokens to emit) avoiding dangling prepositions/names."""
        n = len(self._buf)
        if n <= 2:
            return n

        # Try keeping up to 2 trailing tokens in buffer if the end is an unsafe boundary
        for cut in range(n, max(1, n - 3), -1):
            last_tok = re.sub(r"[^\w\-]", "", self._buf[cut - 1].text).lower()
            if last_tok in UNSAFE_TRAILING_WORDS:
                continue
            if last_tok in self.protected_first_names and cut == n:
                continue
            if SCORELINE_RE.match(last_tok) and cut < n:
                continue
            return cut

        return n

    def _emit_all(self, *, now_s: float) -> Phrase:
        return self._emit_slice(len(self._buf), now_s=now_s)

    def _emit_slice(self, count: int, *, now_s: float) -> Phrase:
        chunk = self._buf[:count]
        self._buf = self._buf[count:]
        text = " ".join(tok.text for tok in chunk)
        return Phrase(
            text=text,
            t_start=chunk[0].t_start,
            t_end=chunk[-1].t_end,
            t_ready=now_s,
            is_critical=is_critical_text(text, self.critical_keywords),
        )
