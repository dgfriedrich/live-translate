"""Continuation football translator on Apple Silicon MLX (Qwen3 / TranslateGemma).

Features:
  - Formats multi-turn ChatML history cleanly via tokenizer.apply_chat_template(..., enable_thinking=False).
  - Reuses a prefilled KV prefix cache for the fixed system prompt ONLY when the tokenized
    full prompt matches the cached prefix token-for-token (eliminating raw prompt mismatch
    and Qwen3 thinking-mode leaks).
  - Deterministic greedy decoding (temp=0.0) so small 1.7B/4B models stay crisp and faithful.
  - Yields control back to MLXExecutor every N tokens so streaming ASR is never starved.
"""

from __future__ import annotations

import re
import time
from typing import Any

from engine.gpu import MLXExecutor, Priority
from engine.protocols import MatchContext, Phrase, TranslationResult

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*", flags=re.DOTALL | re.IGNORECASE)


def build_translation_messages(
    system_prompt: str,
    phrase: Phrase,
    history: list[tuple[str, str]],
    *,
    concise: bool = False,
) -> list[dict[str, str]]:
    """Build single-turn chat messages with read-only context (prevents 4B assistant-echo loops)."""
    lines: list[str] = []
    if history:
        recent_en = " / ".join(en.strip() for _, en in history[-2:] if en.strip())
        if recent_en:
            lines.append(f"Context already spoken (DO NOT repeat these words): {recent_en}")
    if phrase.uncertain_tokens:
        lines.append(
            f"Uncertain name(s): {', '.join(phrase.uncertain_tokens)} — do not guess a player."
        )
    length_hint = "Keep it concise (max 8 words). " if concise else ""
    lines.append(
        f"Translate ONLY the Portuguese text below into natural British English. "
        f"{length_hint}Do NOT explain, do NOT repeat Portuguese words, and do NOT add any extra words or events not present in the Portuguese."
    )
    lines.append(f"Portuguese: {phrase.text.strip()}")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _word_set(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-ZÀ-ÿ0-9]+", text.lower()) if len(w) >= 3}


def is_repetitive_translation(
    source_pt: str,
    english_gb: str,
    history: list[tuple[str, str]],
    *,
    en_overlap_threshold: float = 0.65,
    pt_overlap_threshold: float = 0.55,
) -> bool:
    """Detect when the model echoed a recent English line despite a different Portuguese input."""
    en_words = _word_set(english_gb)
    if len(en_words) < 3 or not history:
        return False
    pt_words = _word_set(source_pt)
    for prev_pt, prev_en in history[-2:]:
        prev_en_words = _word_set(prev_en)
        if not prev_en_words:
            continue
        en_overlap = len(en_words & prev_en_words) / min(len(en_words), len(prev_en_words))
        if en_overlap >= en_overlap_threshold:
            prev_pt_words = _word_set(prev_pt)
            pt_overlap = (
                len(pt_words & prev_pt_words) / min(len(pt_words), len(prev_pt_words))
                if pt_words and prev_pt_words
                else 0.0
            )
            if pt_overlap < pt_overlap_threshold:
                return True
    return False


def slice_cached_suffix_tokens(
    full_tokens: list[int],
    prefix_tokens: list[int],
) -> list[int] | None:
    """Return suffix tokens after prefix_tokens if full_tokens begins with an exact prefix match."""
    if not prefix_tokens or len(full_tokens) <= len(prefix_tokens):
        return None
    if full_tokens[: len(prefix_tokens)] == prefix_tokens:
        return full_tokens[len(prefix_tokens) :]
    return None


def clean_translation_output(raw: str) -> tuple[str, bool]:
    """Strip any reasoning tags/quotes and detect <skip>."""
    cleaned = THINK_TAG_RE.sub("", raw)
    cleaned = UNCLOSED_THINK_RE.sub("", cleaned).strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    if not cleaned or "<skip>" in cleaned.lower():
        return "", True
    first_line = cleaned.splitlines()[0].strip()
    if not first_line or "<skip>" in first_line.lower():
        return "", True
    return first_line, False


_INVENTED_EVENT_CHECKS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\bgoal!", flags=re.IGNORECASE), ("golo", "autogolo")),
    (re.compile(r"\bpenalt(?:y|ies)\b", flags=re.IGNORECASE), ("penálti", "penalti", "grande penalidade")),
    (re.compile(r"\bred card\b|\bsent off\b", flags=re.IGNORECASE), ("vermelho", "expuls")),
    (re.compile(r"\boffside\b", flags=re.IGNORECASE), ("fora de jogo", "impedimento")),
)


def guard_invented_events(source_pt: str, english_gb: str) -> tuple[str, bool]:
    """Reject English output if it invents a major match event absent from the Portuguese source."""
    if not english_gb:
        return "", True
    pt_low = source_pt.lower()
    for en_pattern, pt_triggers in _INVENTED_EVENT_CHECKS:
        if en_pattern.search(english_gb) and not any(t in pt_low for t in pt_triggers):
            return "", True
    return english_gb, False


class QwenMLXTranslator:
    """MLX-LM translator with exact-token KV prefix cache reuse and cooperative GPU yielding."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3-4B-4bit",
        *,
        executor: MLXExecutor | None = None,
        max_output_tokens: int = 32,
        yield_every_n_tokens: int = 4,
    ) -> None:
        self.model_id = model_id
        self.executor = executor
        self.max_output_tokens = max_output_tokens
        self.yield_every_n_tokens = yield_every_n_tokens
        self._model: Any = None
        self._tokenizer: Any = None
        self._system_prompt: str = ""
        self._context = MatchContext()
        self._prefix_cache: Any = None
        self._prefix_tokens: list[int] = []
        self._can_trim_cache: bool = False

    def _run_gpu(self, fn):
        if self.executor is not None:
            return self.executor.run_sync(Priority.TRANSLATE, fn)
        return fn()

    def load(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load as lm_load  # type: ignore[import-not-found]

        self._model, self._tokenizer = self._run_gpu(lambda: lm_load(self.model_id))

    def set_match_context(self, context: MatchContext, system_prompt: str) -> None:
        self._context = context
        self._system_prompt = system_prompt
        self._prefix_cache = None
        self._prefix_tokens = []
        self._can_trim_cache = False
        if self._model is not None:
            self._build_prefix_cache()

    def _apply_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
    ) -> str:
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            except (AttributeError, TypeError, ValueError):
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        except (AttributeError, ValueError):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def _build_prefix_cache(self) -> None:
        """Prefill KV cache for the exact tokenized system turn if model supports trimmable cache."""
        if not self._system_prompt or self._model is None or self._tokenizer is None:
            return
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
            from mlx_lm.models.cache import (  # type: ignore[import-not-found]
                can_trim_prompt_cache,
                make_prompt_cache,
            )

            def _prefill() -> tuple[Any, list[int], bool]:
                cache = make_prompt_cache(self._model)
                if not bool(can_trim_prompt_cache(cache)):
                    return None, [], False
                prefix_text = self._apply_template(
                    [{"role": "system", "content": self._system_prompt}],
                    add_generation_prompt=False,
                )
                tokens = list(self._tokenizer.encode(prefix_text))
                if not tokens:
                    return None, [], False
                arr = mx.array([tokens])
                self._model(arr, cache=cache)
                mx.eval([c.state for c in cache if hasattr(c, "state")])
                return cache, tokens, True

            self._prefix_cache, self._prefix_tokens, self._can_trim_cache = self._run_gpu(_prefill)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            self._prefix_cache = None
            self._prefix_tokens = []
            self._can_trim_cache = False

    def _decode_once(
        self,
        phrase: Phrase,
        history: list[tuple[str, str]],
        *,
        concise: bool,
    ) -> tuple[str, bool]:
        from mlx_lm.generate import stream_generate  # type: ignore[import-not-found]
        from mlx_lm.models.cache import trim_prompt_cache  # type: ignore[import-not-found]

        try:
            from mlx_lm.sample_utils import (  # type: ignore[import-not-found]
                make_logits_processors,
                make_sampler,
            )

            sampler = make_sampler(temp=0.0)
            logits_processors = make_logits_processors(repetition_penalty=1.15)
        except ImportError:
            sampler = None
            logits_processors = None

        messages = build_translation_messages(
            self._system_prompt, phrase, history, concise=concise
        )
        full_prompt = self._apply_template(messages, add_generation_prompt=True)
        full_tokens = list(self._tokenizer.encode(full_prompt))

        suffix_tokens = (
            slice_cached_suffix_tokens(full_tokens, self._prefix_tokens)
            if self._can_trim_cache and self._prefix_cache is not None
            else None
        )
        use_cache = suffix_tokens is not None
        prompt_tokens = suffix_tokens if use_cache else full_tokens
        cache = self._prefix_cache if use_cache else None

        gen_kwargs: dict[str, Any] = {
            "prompt": prompt_tokens,
            "max_tokens": self.max_output_tokens,
            "prompt_cache": cache,
        }
        if sampler is not None:
            gen_kwargs["sampler"] = sampler
        if logits_processors is not None:
            gen_kwargs["logits_processors"] = logits_processors

        pieces: list[str] = []
        gen = stream_generate(self._model, self._tokenizer, **gen_kwargs)

        # Pull tokens in small batches through MLXExecutor so ASR/TTS can preempt
        finished = False
        while not finished:
            def _step_batch() -> tuple[list[str], bool]:
                batch: list[str] = []
                done = False
                for _ in range(self.yield_every_n_tokens):
                    try:
                        resp = next(gen)
                        batch.append(resp.text)
                    except StopIteration:
                        done = True
                        break
                return batch, done

            batch_texts, finished = self._run_gpu(_step_batch)
            pieces.extend(batch_texts)

        if use_cache and self._prefix_cache is not None:
            prefix_len = len(self._prefix_tokens)

            def _trim() -> None:
                cur_offset = getattr(self._prefix_cache[0], "offset", prefix_len)
                extra = max(0, int(cur_offset) - prefix_len)
                if extra > 0:
                    trim_prompt_cache(self._prefix_cache, extra)

            self._run_gpu(_trim)

        english, skipped = clean_translation_output("".join(pieces))
        if not skipped:
            english, skipped = guard_invented_events(phrase.text, english)
        return english, skipped

    def translate(
        self,
        phrase: Phrase,
        history: list[tuple[str, str]],
        *,
        concise: bool = False,
    ) -> TranslationResult:
        self.load()
        t0 = time.perf_counter()

        english, skipped = self._decode_once(phrase, history, concise=concise)
        if not skipped and history and is_repetitive_translation(phrase.text, english, history):
            # Retry once with empty history so the model cannot echo the previous English line
            english, skipped = self._decode_once(phrase, [], concise=concise)
            if not skipped and is_repetitive_translation(phrase.text, english, history):
                english, skipped = "", True

        mt_ms = (time.perf_counter() - t0) * 1000.0
        return TranslationResult(
            source_pt=phrase.text,
            english_gb=english,
            skipped=skipped,
            t_start=phrase.t_start,
            t_end=phrase.t_end,
            mt_ms=round(mt_ms, 1),
        )
