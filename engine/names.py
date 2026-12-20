"""Post-ASR squad name resolver using Portuguese phonetic normalization and edit similarity.

Because Voxtral Realtime streaming sessions do not accept an initial_prompt or hotword list,
this resolver corrects high-confidence ASR misspellings of active squad players after ASR
and flags low-confidence near-misses so the translator never guesses a player.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

# Common Portuguese words that must never be rewritten into player surnames
PT_STOPWORDS = frozenset(
    {
        "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
        "e", "ele", "ela", "em", "entre", "esta", "este", "foi", "fora", "golo",
        "grande", "ha", "jogo", "la", "livre", "mais", "mas", "muito", "na", "nao",
        "nas", "no", "nos", "o", "os", "ou", "para", "pela", "pelo", "penalti",
        "pode", "por", "porque", "que", "remate", "se", "sem", "ser", "so", "sobre",
        "tambem", "tem", "ter", "tudo", "um", "uma", "vai", "bola", "baliza", "canto",
        "area", "campo", "relvado", "defesa", "ataque", "passe", "falta", "arbitro",
        "equipa", "direita", "esquerda", "frente", "tras", "cima", "baixo", "agora",
        "bem", "mal", "bom", "boa", "aqui", "ali", "ja", "ainda",
    }
)


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def pt_phonetic_key(text: str) -> str:
    """Coarse European Portuguese phonetic key for surname and club matching."""
    s = text.lower().replace("ç", "s")
    s = strip_accents(s)
    s = re.sub(r"[^a-z\s]", "", s)
    # Soft c before e/i sounds like /s/ in Portuguese (e.g. Guiraci -> Guirassy, Porúcia -> Borussia)
    s = re.sub(r"c(?=[ei])", "s", s)
    # Collapse common PT/foreign orthographic confusions in ASR
    replacements = [
        ("lh", "l"),
        ("nh", "n"),
        ("ch", "x"),
        ("sh", "x"),
        ("ph", "f"),
        ("qu", "k"),
        ("ck", "k"),
        ("c", "k"),
        ("y", "i"),
        ("w", "v"),
        ("z", "s"),
        ("ss", "s"),
        ("rr", "r"),
        ("h", ""),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    # Collapse repeated letters
    s = re.sub(r"(.)\1+", r"\1", s)
    return s.strip()


@dataclass(slots=True)
class NameReplacement:
    original: str
    resolved: str
    score: float


@dataclass(slots=True)
class NameResolutionResult:
    text: str
    replacements: list[NameReplacement] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)


class NameResolver:
    """Resolves ASR tokens against the active squad list with strict confidence gating."""

    def __init__(
        self,
        squad_names: list[str],
        replace_threshold: float = 0.80,
        uncertain_threshold: float = 0.68,
    ) -> None:
        self.replace_threshold = replace_threshold
        self.uncertain_threshold = uncertain_threshold
        self._candidates: list[tuple[str, str, str, int]] = []
        self.set_squad(squad_names)

    def set_squad(self, squad_names: list[str]) -> None:
        self._candidates = []
        seen: set[str] = set()
        for full_name in squad_names:
            clean = full_name.strip()
            if not clean:
                continue
            parts = clean.split()
            forms = [clean]
            # Also register surname/mononym if distinct and >= 4 chars
            if len(parts) > 1 and len(parts[-1]) >= 4:
                forms.append(parts[-1])
            for form in forms:
                norm = strip_accents(form).lower()
                if norm in seen or norm in PT_STOPWORDS:
                    continue
                seen.add(norm)
                self._candidates.append((form, norm, pt_phonetic_key(form), len(form.split())))
        # Prefer multi-word matches first
        self._candidates.sort(key=lambda item: (-item[3], -len(item[0])))

    def _score(self, surface: str, cand_norm: str, cand_phon: str) -> float:
        surf_norm = strip_accents(surface).lower()
        surf_phon = pt_phonetic_key(surface)
        if not surf_norm or not surf_phon:
            return 0.0
        char_sim = SequenceMatcher(None, surf_norm, cand_norm).ratio()
        phon_sim = SequenceMatcher(None, surf_phon, cand_phon).ratio()
        return 0.45 * char_sim + 0.55 * phon_sim

    def resolve(self, text: str) -> NameResolutionResult:
        if not self._candidates or not text.strip():
            return NameResolutionResult(text=text)

        tokens = re.findall(r"\S+", text)
        out_tokens: list[str] = []
        replacements: list[NameReplacement] = []
        uncertain: list[str] = []

        i = 0
        while i < len(tokens):
            matched = False
            # Try 2-word spans then 1-word spans
            for span in (2, 1):
                if i + span > len(tokens):
                    continue
                raw_span = " ".join(tokens[i : i + span])
                # Preserve leading/trailing punctuation
                m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", raw_span, flags=re.UNICODE)
                if not m:
                    continue
                prefix, core, suffix = m.group(1), m.group(2), m.group(3)
                core_norm = strip_accents(core).lower()
                if span == 1 and (len(core_norm) < 4 or core_norm in PT_STOPWORDS):
                    continue
                if span == 2:
                    first_word = strip_accents(re.sub(r"[^\w]", "", tokens[i])).lower()
                    if first_word in PT_STOPWORDS:
                        continue

                best_form = ""
                best_score = 0.0
                for cand_form, cand_norm, cand_phon, cand_words in self._candidates:
                    if cand_words != span:
                        continue
                    # Avoid wildly different lengths
                    if abs(len(core_norm) - len(cand_norm)) > max(3, len(cand_norm) // 2):
                        continue
                    sc = self._score(core, cand_norm, cand_phon)
                    if sc > best_score:
                        best_score = sc
                        best_form = cand_form

                if best_score >= self.replace_threshold:
                    out_tokens.append(f"{prefix}{best_form}{suffix}")
                    if core != best_form:
                        replacements.append(
                            NameReplacement(original=core, resolved=best_form, score=round(best_score, 3))
                        )
                    i += span
                    matched = True
                    break
                if span == 1 and best_score >= self.uncertain_threshold and core[0:1].isupper():
                    uncertain.append(core)

            if not matched:
                out_tokens.append(tokens[i])
                i += 1

        return NameResolutionResult(
            text=" ".join(out_tokens),
            replacements=replacements,
            uncertain=uncertain,
        )
