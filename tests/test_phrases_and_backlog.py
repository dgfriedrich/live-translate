"""Tests for deterministic PhraseBuilder presets and BacklogController critical-event shielding."""

from __future__ import annotations

from engine.backlog import BacklogController
from engine.phrases import PhraseBuilder
from engine.protocols import Phrase, PresetConfig, TranscriptToken


def test_phrase_builder_respects_min_words_on_punctuation_and_safe_cuts() -> None:
    fast = PresetConfig(
        name="fast",
        max_duration_s=2.0,
        max_words=6,
        min_words_on_punct=3,
        pause_flush_s=0.30,
    )
    builder = PhraseBuilder(preset=fast, protected_names={"Diogo Costa"})

    # Punctuation after 1 word should NOT flush under fast preset (min_words_on_punct=3)
    assert builder.push(TranscriptToken("Passe,", 0.0, 0.2), now_s=0.2) == []
    assert builder.push(TranscriptToken("bola", 0.2, 0.4), now_s=0.4) == []
    emitted = builder.push(TranscriptToken("fora!", 0.4, 0.6), now_s=0.6)
    assert len(emitted) == 1
    assert emitted[0].text == "Passe, bola fora!"

    # Ceiling cut should NOT leave trailing preposition 'para' at end of emitted phrase
    words = ["Avança", "rápido", "pela", "direita", "bola", "para"]
    out: list[Phrase] = []
    t = 1.0
    for w in words:
        out.extend(builder.push(TranscriptToken(w, t, t + 0.2), now_s=t + 0.2))
        t += 0.2
    assert len(out) == 1
    assert not out[0].text.endswith("para")
    # 'para' remains buffered for the next phrase
    rest = builder.flush(now_s=t + 0.1)
    assert rest[0].text == "para"


def test_backlog_controller_measures_age_from_phrase_end_and_shields_critical_events() -> None:
    ctrl = BacklogController(
        normal_age_s=1.2,
        merge_age_s=2.5,
        hard_drop_age_s=3.8,
        speed_normal=1.0,
        speed_catchup=1.15,
        speed_max=1.25,
    )

    # Single phrase with t_start=0.0, t_end=2.0 arriving at now_s=2.8 -> age from END is 0.8s (< 1.2s)
    ctrl.enqueue(Phrase(text="Passe curto no meio-campo", t_start=0.0, t_end=2.0, t_ready=2.6))
    d1 = ctrl.pop_next(now_s=2.8)
    assert d1 is not None
    assert d1.speed == 1.0
    assert d1.concise is False

    # Stale non-critical phrase (> 3.8s old) gets dropped in favor of newer phrase
    ctrl.enqueue(Phrase(text="Posse tranquila atrás", t_start=1.0, t_end=2.0, t_ready=2.5, is_critical=False))
    ctrl.enqueue(Phrase(text="Cruzamento ao segundo poste", t_start=5.5, t_end=6.2, t_ready=6.7, is_critical=False))
    d2 = ctrl.pop_next(now_s=6.8)
    assert d2 is not None
    assert d2.dropped_count == 1
    assert d2.phrase.text == "Cruzamento ao segundo poste"

    # Critical event ('Golo!') MUST NEVER be dropped even when > 3.8s old
    ctrl.enqueue(Phrase(text="Golo do Sporting!", t_start=1.0, t_end=2.0, t_ready=2.5, is_critical=True))
    ctrl.enqueue(Phrase(text="Os adeptos festejam", t_start=6.0, t_end=6.8, t_ready=7.1, is_critical=False))
    d3 = ctrl.pop_next(now_s=7.2)
    assert d3 is not None
    assert d3.dropped_count == 0
    assert "Golo do Sporting!" in d3.phrase.text
    assert d3.phrase.is_critical is True
    assert d3.speed == 1.25
