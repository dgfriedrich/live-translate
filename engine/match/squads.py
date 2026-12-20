"""Match context, glossary loader, manual squad paste parser, and optional ESPN lineup fetcher."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx
import yaml

from engine.protocols import MatchContext

DEFAULT_GLOSSARY_PATH = Path(__file__).with_name("glossary.yaml")
DEFAULT_LEXICON_PATH = Path(__file__).with_name("lexicon.yaml")

ESPN_LEAGUES = {
    "primeira_liga": "por.1",
    "champions_league": "uefa.champions",
    "europa_league": "uefa.europa",
    "premier_league": "eng.1",
    "la_liga": "esp.1",
}


def load_glossary(path: Path = DEFAULT_GLOSSARY_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_lexicon(path: Path = DEFAULT_LEXICON_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return dict(data.get("overrides") or {})


def parse_squad_text(raw: str) -> MatchContext:
    """Parse a manually pasted squad list into a MatchContext.

    Accepts flexible formats:
      Benfica vs Sporting
      1. Trubin
      6. Bah, 30. Otamendi, 9. Gyökeres
      - Di María
    """
    ctx = MatchContext()
    players: list[str] = []
    seen: set[str] = set()

    seen_header_candidate = False
    for line in raw.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if not seen_header_candidate:
            seen_header_candidate = True
            if re.search(r"\b(?:vs\.?|v\.?|x)\b|\s-\s", cleaned, flags=re.IGNORECASE):
                parts = re.split(
                    r"\s+(?:vs\.?|v\.?|x|-)\s+", cleaned, maxsplit=1, flags=re.IGNORECASE
                )
                if len(parts) == 2:
                    ctx.home_team, ctx.away_team = parts[0].strip(), parts[1].strip()
                    continue

        # Allow comma/semicolon-separated names on one line
        for piece in re.split(r"[,;]", cleaned):
            item = piece.strip()
            # Strip leading shirt numbers / bullets (e.g. "9. Gyökeres", "#10 - Di María")
            item = re.sub(r"^(?:[-*•]\s*)?#?\d{1,2}\s*[.):-]?\s*", "", item).strip()
            # Strip trailing position tags like "(GK)" or "(C)"
            item = re.sub(r"\s*\([^)]*\)\s*$", "", item).strip()
            if len(item) >= 2 and item.lower() not in seen:
                seen.add(item.lower())
                players.append(item)

    ctx.players = players
    return ctx


def build_translator_system_prompt(
    context: MatchContext,
    glossary: dict[str, Any] | None = None,
) -> str:
    """Build the fixed prefix system prompt cached in MLX KV memory."""
    glossary = glossary or load_glossary()
    rules = glossary.get("strict_rules") or []
    terms = glossary.get("terms") or {}

    lines = [
        "You are a strict real-time Portuguese (pt-PT) to British English (en-GB) football translator.",
        "Translate ONLY the exact meaning of the Portuguese input into crisp spoken British English.",
        "NEVER add extra clauses, opinions, hype, meta-commentary, or unmentioned events.",
        "Output ONLY the English translation — no quotes, no labels, no Portuguese words.",
        "",
        "STRICT RULES:",
    ]
    for r in rules:
        lines.append(f"- {r}")

    lines.append("")
    lines.append("KEY PT-PT -> EN-GB TERMS:")
    for pt, en in terms.items():
        lines.append(f"- {pt} -> {en}")

    if context.home_team or context.away_team:
        lines.append("")
        lines.append(f"MATCH: {context.home_team or '?'} vs {context.away_team or '?'}")
        if context.score:
            lines.append(f"SCORE: {context.score}")
    if context.players:
        lines.append("SQUAD PLAYERS (use exact spellings; never invent a player if unsure):")
        lines.append(", ".join(context.players))
    if context.coaches:
        lines.append("COACHES: " + ", ".join(context.coaches))
    if context.extra_notes:
        lines.append("NOTES: " + context.extra_notes)

    return "\n".join(lines)


def fetch_espn_matches(league_slug: str = "por.1", timeout_s: float = 8.0) -> list[dict[str, str]]:
    """Optional convenience helper: list today's matches from ESPN's undocumented public endpoint."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/scoreboard"
    resp = httpx.get(url, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    matches: list[dict[str, str]] = []
    for ev in data.get("events", []):
        matches.append(
            {
                "id": str(ev.get("id", "")),
                "name": str(ev.get("name", "")),
                "short_name": str(ev.get("shortName", "")),
                "date": str(ev.get("date", "")),
                "league": league_slug,
            }
        )
    return matches


def fetch_espn_lineup(
    event_id: str,
    league_slug: str = "por.1",
    timeout_s: float = 8.0,
) -> MatchContext:
    """Optional convenience helper: fetch starting XIs and subs for a match from ESPN."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_slug}/summary"
    resp = httpx.get(url, params={"event": event_id}, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()

    ctx = MatchContext()
    header = data.get("header", {})
    comps = header.get("competitions", [])
    if comps:
        competitors = comps[0].get("competitors", [])
        for c in competitors:
            team_name = c.get("team", {}).get("displayName", "")
            if c.get("homeAway") == "home":
                ctx.home_team = team_name
            elif c.get("homeAway") == "away":
                ctx.away_team = team_name

    players: list[str] = []
    seen: set[str] = set()
    for roster in data.get("rosters", []):
        for entry in roster.get("roster", []):
            athlete = entry.get("athlete", {})
            name = athlete.get("displayName") or athlete.get("shortName") or ""
            name = name.strip()
            if name and name.lower() not in seen:
                seen.add(name.lower())
                players.append(name)
    ctx.players = players
    return ctx
