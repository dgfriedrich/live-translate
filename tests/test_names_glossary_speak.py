"""Tests for NameResolver, corrected glossary, pronunciation lexicon, silence trim, GPU priority, and WER."""

from __future__ import annotations

import threading
import time

import numpy as np

from bench.metrics import squad_name_recall, word_error_rate
from engine.gpu import MLXExecutor, Priority
from engine.match.squads import (
    build_translator_system_prompt,
    load_glossary,
    load_lexicon,
    parse_squad_text,
)
from engine.names import NameResolver
from engine.protocols import Phrase
from engine.speak import apply_pronunciation_lexicon, select_commentary_instruct, trim_silence
from engine.translate import (
    build_translation_messages,
    clean_translation_output,
    guard_invented_events,
    is_repetitive_translation,
    slice_cached_suffix_tokens,
)


def test_name_resolver_fixes_phonetic_typos_without_touching_stopwords() -> None:
    resolver = NameResolver(
        [
            "Viktor Gyökeres",
            "Francisco Trincão",
            "Morten Hjulmand",
            "Serhou Guirassy",
            "Nico Schlotterbeck",
            "RB Leipzig",
            "Borussia Dortmund",
        ]
    )
    res = resolver.resolve("Grande remate de Giokeres para a baliza com passe de Trincao!")
    assert "Gyökeres" in res.text
    assert "Trincão" in res.text
    assert "baliza" in res.text
    assert len(res.replacements) == 2

    dazn = resolver.resolve(
        "O primeiro remate é do Leipzig. Tínhamos ali o Guiraci. Oferece a bola a Nico Schlatterbeck. Lançamentos para o Porúcia Dortmund."
    )
    assert "do Leipzig." in dazn.text
    assert "Guirassy" in dazn.text
    assert "Nico Schlotterbeck" in dazn.text
    assert "Borussia Dortmund" in dazn.text


def test_glossary_distinguishes_golo_from_baliza() -> None:
    glossary = load_glossary()
    terms = glossary["terms"]
    assert "golo" in terms
    assert "baliza" in terms
    assert "NEVER" in terms["baliza"]

    ctx = parse_squad_text(
        """
        Benfica vs Sporting
        1. Trubin, 9. Gyökeres (C)
        11. Di María
        """
    )
    assert ctx.home_team == "Benfica"
    assert ctx.away_team == "Sporting"
    assert ctx.players == ["Trubin", "Gyökeres", "Di María"]

    prompt = build_translator_system_prompt(ctx, glossary)
    assert "Only translate 'golo'" in prompt
    assert "Gyökeres" in prompt


def test_pronunciation_lexicon_and_silence_trim() -> None:
    lexicon = load_lexicon()
    out = apply_pronunciation_lexicon("Gyökeres passes to João near Estádio da Luz.", lexicon)
    assert "[Gyökeres](/ˈjɜːkərɪʃ/)" in out
    assert "[João](/ʒuˈaʊ/)" in out
    assert "[Estádio da Luz](/ɪˈstɑːdju də luːʃ/)" in out
    # Idempotent: applying twice must not double-wrap
    assert apply_pronunciation_lexicon(out, lexicon) == out

    silence = np.zeros(4800, dtype=np.float32)  # 200 ms
    tone = np.full(2400, 0.2, dtype=np.float32)  # 100 ms
    padded = np.concatenate([silence, tone, silence])
    trimmed = trim_silence(padded, sample_rate=24000, threshold_db=-42.0, pad_ms=25.0)
    assert 2400 <= len(trimmed) <= 4000


def test_mlx_executor_runs_strict_priority_order() -> None:
    ex = MLXExecutor()
    order: list[str] = []
    gate = threading.Event()

    # Hold worker briefly so queued tasks are prioritized deterministically
    f_hold = ex.submit(Priority.TRANSLATE, lambda: gate.wait(1.0))
    time.sleep(0.02)
    f_mt = ex.submit(Priority.TRANSLATE, lambda: order.append("mt"))
    f_tts = ex.submit(Priority.TTS, lambda: order.append("tts"))
    f_asr = ex.submit(Priority.ASR, lambda: order.append("asr"))
    gate.set()

    for f in (f_hold, f_mt, f_tts, f_asr):
        f.result(timeout=2.0)
    ex.shutdown()

    assert order == ["asr", "tts", "mt"]


def test_wer_and_squad_name_recall_metrics() -> None:
    ref = "Gyökeres remata à baliza e Trincão marca golo"
    hyp = "Gyokeres remata a baliza e Trincao marca"
    wer = word_error_rate(ref, hyp)
    assert 0.10 <= wer <= 0.20

    rec, ment, ratio = squad_name_recall(ref, hyp, ["Viktor Gyökeres", "Francisco Trincão"])
    assert (rec, ment, ratio) == (2, 2, 1.0)


def test_translation_messages_prefix_slicing_and_clean_output() -> None:
    ph = Phrase(text="Oferece a bola a Nico Schlotterbeck.", t_start=0.0, t_end=1.5, t_ready=2.0)
    msgs = build_translation_messages(
        "SYS",
        ph,
        history=[("Este é Orbán.", "This is Orbán.")],
        concise=True,
    )
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "DO NOT repeat" in msgs[-1]["content"]
    assert "This is Orbán." in msgs[-1]["content"]
    assert "Oferece a bola a Nico Schlotterbeck." in msgs[-1]["content"]
    assert "max 8 words" in msgs[-1]["content"]

    assert slice_cached_suffix_tokens([1, 2, 3, 4, 5], [1, 2, 3]) == [4, 5]
    assert slice_cached_suffix_tokens([1, 9, 3, 4, 5], [1, 2, 3]) is None

    assert clean_translation_output("<think>reasoning</think>\nHe lays it off to Schlotterbeck.") == (
        "He lays it off to Schlotterbeck.",
        False,
    )
    assert clean_translation_output("<think>unclosed reasoning...") == ("", True)
    assert clean_translation_output("<skip>") == ("", True)

    assert guard_invented_events("Vai ter de trocar de camisola.", "Goal! What a strike!") == ("", True)
    assert guard_invented_events("Remate à baliza!", "Shot on target!") == ("Shot on target!", False)
    assert guard_invented_events("Golo do Sporting!", "Goal! Sporting score!") == (
        "Goal! Sporting score!",
        False,
    )
    assert guard_invented_events("Não passa por Rão.", "No penalty.") == ("", True)
    assert guard_invented_events("Não há penálti.", "No penalty.") == ("No penalty.", False)

    # Anti-repetition detector catches copied English on new Portuguese input
    hist = [("Ele mérito extraordinário", "He's got the quality to take this team forward.")]
    assert (
        is_repetitive_translation(
            "consegue circular de um corredor ao outro",
            "He's got the quality to take this team forward.",
            hist,
        )
        is True
    )
    assert (
        is_repetitive_translation(
            "consegue circular de um corredor ao outro",
            "They switch play cleanly from wing to wing.",
            hist,
        )
        is False
    )

    assert "Thrilled" in select_commentary_instruct(energy_ratio=1.9, text="What a shot!")
    assert "urgent" in select_commentary_instruct(energy_ratio=1.4, text="Moving up the wing.")
    assert "Lively" in select_commentary_instruct(energy_ratio=1.0, text="Short pass in midfield.")



