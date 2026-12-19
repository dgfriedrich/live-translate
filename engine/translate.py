"""Continuation football translator on Apple Silicon MLX (Qwen3 / TranslateGemma).

Features:
  - Fixed system prompt KV-cache prefix (trimmed back to prefix length after each phrase
    when supported by the model cache, falling back gracefully if not trimmable).
  - Translates as a continuation using the last 3 (pt, en) pairs.
  - Yields control back to MLXExecutor every N tokens so streaming ASR is never starved.
  - Supports <skip> for filler/crowd noise without unpredictable <wait> tokens.
"""

from __future__ import annotations

import re
import time
from typing import Any

from engine.gpu import MLXExecutor, Priority
from engine.protocols import MatchContext, Phrase, TranslationResult

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def build_continuation_user_prompt(
    phrase: Phrase,
    history: list[tuple[str, str]],
    *,
    concise: bool = False,
) -> str:
    """Build compact continuation prompt using recent source/target pairs."""
    lines: list[str] = []
    if history:
        lines.append("Recent context (continue smoothly; do not repeat already-spoken English):")
        for pt, en in history[-3:]:
            lines.append(f"  PT: {pt}")
            lines.append(f"  EN: {en}")
        lines.append("")
    if phrase.uncertain_tokens:
        lines.append(
            f"Uncertain player name(s): {', '.join(phrase.uncertain_tokens)} "
            "(do NOT guess a player; use 'he' or position if unsure)."
        )
    style = "Be extra concise (punchy 4-8 words max)." if concise else "Keep it natural and punchy."
    lines.append(f"Translate the next PT-PT commentary chunk to spoken EN-GB. {style}")
    lines.append(f"PT: {phrase.text}")
    lines.append("EN:")
    return "\n".join(lines)


def clean_translation_output(raw: str) -> tuple[str, bool]:
    """Strip any reasoning tags/quotes and detect <skip>."""
    cleaned = THINK_TAG_RE.sub("", raw).strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    if not cleaned or "<skip>" in cleaned.lower():
        return "", True
    # Keep first line only in case small model adds trailing commentary
    first_line = cleaned.splitlines()[0].strip()
    if not first_line or "<skip>" in first_line.lower():
        return "", True
    return first_line, False


class QwenMLXTranslator:
    """MLX-LM translator with KV prefix cache reuse and cooperative GPU yielding."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3-1.7B-4bit",
        *,
        executor: MLXExecutor | None = None,
        max_output_tokens: int = 28,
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
        self._prefix_len: int = 0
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
        self._prefix_len = 0
        if self._model is not None:
            self._build_prefix_cache()

    def _build_prefix_cache(self) -> None:
        """Prefill KV cache for the fixed system prompt if model supports trimmable cache."""
        if not self._system_prompt or self._model is None or self._tokenizer is None:
            return
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
            from mlx_lm.models.cache import (  # type: ignore[import-not-found]
                can_trim_prompt_cache,
                make_prompt_cache,
            )

            def _prefill() -> tuple[Any, int, bool]:
                cache = make_prompt_cache(self._model)
                trimmable = bool(can_trim_prompt_cache(cache))
                if not trimmable:
                    return None, 0, False
                prefix_text = self._format_system_prefix()
                tokens = self._tokenizer.encode(prefix_text)
                arr = mx.array([tokens])
                self._model(arr, cache=cache)
                mx.eval([c.state for c in cache if hasattr(c, "state")])
                return cache, len(tokens), True

            self._prefix_cache, self._prefix_len, self._can_trim_cache = self._run_gpu(_prefill)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            self._prefix_cache = None
            self._prefix_len = 0
            self._can_trim_cache = False

    def _format_system_prefix(self) -> str:
        messages = [{"role": "system", "content": self._system_prompt}]
        try:
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except (AttributeError, TypeError, ValueError):
            return f"System: {self._system_prompt}\n"

    def _format_full_prompt(self, user_content: str) -> str:
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            # Disable Qwen3 thinking mode so decode stays fast (~10-20 tokens)
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except (AttributeError, TypeError, ValueError):
                return f"{self._system_prompt}\n\n{user_content}"

    def translate(
        self,
        phrase: Phrase,
        history: list[tuple[str, str]],
        *,
        concise: bool = False,
    ) -> TranslationResult:
        self.load()
        t0 = time.perf_counter()
        user_prompt = build_continuation_user_prompt(phrase, history, concise=concise)

        from mlx_lm.generate import stream_generate  # type: ignore[import-not-found]
        from mlx_lm.models.cache import trim_prompt_cache  # type: ignore[import-not-found]

        use_cache = self._can_trim_cache and self._prefix_cache is not None
        if use_cache:
            prompt_text = f"\nUser: {user_prompt}\nAssistant:"
            cache = self._prefix_cache
        else:
            prompt_text = self._format_full_prompt(user_prompt)
            cache = None

        pieces: list[str] = []
        gen = stream_generate(
            self._model,
            self._tokenizer,
            prompt=prompt_text,
            max_tokens=self.max_output_tokens,
            prompt_cache=cache,
        )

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
            def _trim() -> None:
                cur_offset = getattr(self._prefix_cache[0], "offset", self._prefix_len)
                extra = max(0, int(cur_offset) - self._prefix_len)
                if extra > 0:
                    trim_prompt_cache(self._prefix_cache, extra)

            self._run_gpu(_trim)

        mt_ms = (time.perf_counter() - t0) * 1000.0
        english, skipped = clean_translation_output("".join(pieces))
        return TranslationResult(
            source_pt=phrase.text,
            english_gb=english,
            skipped=skipped,
            t_start=phrase.t_start,
            t_end=phrase.t_end,
            mt_ms=round(mt_ms, 1),
        )
