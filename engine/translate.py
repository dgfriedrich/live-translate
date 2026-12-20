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
    """Build multi-turn chat messages so instruct models translate cleanly as a continuation."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for pt, en in history[-3:]:
        if pt.strip() and en.strip():
            messages.append({"role": "user", "content": pt.strip()})
            messages.append({"role": "assistant", "content": en.strip()})

    user_parts: list[str] = []
    if phrase.uncertain_tokens:
        user_parts.append(
            f"[Uncertain name: {', '.join(phrase.uncertain_tokens)} — do not guess a player]"
        )
    if concise:
        user_parts.append("[Concise, max 8 words]")
    user_parts.append(phrase.text.strip())
    messages.append({"role": "user", "content": " ".join(user_parts)})
    return messages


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

    def translate(
        self,
        phrase: Phrase,
        history: list[tuple[str, str]],
        *,
        concise: bool = False,
    ) -> TranslationResult:
        self.load()
        t0 = time.perf_counter()

        from mlx_lm.generate import stream_generate  # type: ignore[import-not-found]
        from mlx_lm.models.cache import trim_prompt_cache  # type: ignore[import-not-found]

        try:
            from mlx_lm.sample_utils import make_sampler  # type: ignore[import-not-found]

            sampler = make_sampler(temp=0.0)
        except ImportError:
            sampler = None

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

        mt_ms = (time.perf_counter() - t0) * 1000.0
        english, skipped = clean_translation_output("".join(pieces))
        if not skipped:
            english, skipped = guard_invented_events(phrase.text, english)
        return TranslationResult(
            source_pt=phrase.text,
            english_gb=english,
            skipped=skipped,
            t_start=phrase.t_start,
            t_end=phrase.t_end,
            mt_ms=round(mt_ms, 1),
        )
