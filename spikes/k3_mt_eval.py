"""Phase 0 K3 — Blind translation quality & latency preset evaluator.

Chunks a PT-PT transcript under ultra / fast / balanced presets, translates with each
candidate MLX model (e.g. Qwen3-1.7B-4bit vs Qwen3-4B-4bit), reports decode latency
on Apple M5 (153.6 GB/s), and generates a shuffled blind listening/reading rating sheet.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

from bench.metrics import percentile
from engine.match.squads import build_translator_system_prompt, load_glossary, parse_squad_text
from engine.phrases import PhraseBuilder
from engine.protocols import MatchContext, Phrase, PresetConfig, TranscriptToken
from engine.translate import QwenMLXTranslator


def chunk_transcript_by_preset(
    transcript: str,
    preset: PresetConfig,
    assumed_wps: float = 3.0,
) -> list[Phrase]:
    builder = PhraseBuilder(preset=preset)
    phrases: list[Phrase] = []
    t = 0.0
    dt = 1.0 / assumed_wps
    for word in transcript.split():
        tok = TranscriptToken(text=word, t_start=t, t_end=t + dt)
        t += dt
        phrases.extend(builder.push(tok, now_s=t))
    phrases.extend(builder.flush(now_s=t))
    return phrases


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 K3: Blind translation & preset evaluation")
    parser.add_argument("--transcript", type=Path, required=True, help="PT-PT transcript .txt file")
    parser.add_argument("--squad", type=Path, default=None, help="Optional squad list .txt")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mlx-community/Qwen3-1.7B-4bit", "mlx-community/Qwen3-4B-4bit"],
        help="MLX translator models to compare",
    )
    parser.add_argument("--max-phrases", type=int, default=100, help="Max phrases per preset")
    parser.add_argument("--blind-out", type=Path, default=Path("outputs/k3_blind_eval.md"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    transcript = args.transcript.read_text(encoding="utf-8").strip()
    ctx = (
        parse_squad_text(args.squad.read_text(encoding="utf-8"))
        if args.squad and args.squad.exists()
        else MatchContext()
    )
    sys_prompt = build_translator_system_prompt(ctx, load_glossary())

    presets = {
        name: PresetConfig(name=name, **vals)
        for name, vals in cfg["presets"].items()
    }

    blind_entries: list[dict[str, str]] = []
    for model_id in args.models:
        print(f"\n[K3] Loading translator: {model_id}")
        translator = QwenMLXTranslator(model_id=model_id)
        translator.load()
        translator.set_match_context(ctx, sys_prompt)

        for preset_name, preset_cfg in presets.items():
            phrases = chunk_transcript_by_preset(transcript, preset_cfg)[: args.max_phrases]
            history: list[tuple[str, str]] = []
            latencies: list[float] = []
            skipped = 0

            for ph in phrases:
                res = translator.translate(ph, history, concise=False)
                latencies.append(res.mt_ms)
                if res.skipped:
                    skipped += 1
                else:
                    history.append((ph.text, res.english_gb))
                    history = history[-3:]
                blind_entries.append(
                    {
                        "model": model_id,
                        "preset": preset_name,
                        "pt": ph.text,
                        "en": res.english_gb if not res.skipped else "<skip>",
                        "mt_ms": f"{res.mt_ms:.1f}",
                    }
                )

            p50 = percentile(latencies, 0.50)
            p95 = percentile(latencies, 0.95)
            print(
                f"  preset={preset_name:8s} | phrases={len(phrases):3d} | "
                f"MT p50={p50:5.1f}ms | p95={p95:5.1f}ms | skipped={skipped}"
            )
            for sample in blind_entries[-min(3, len(phrases)) :]:
                print(f"    PT: {sample['pt']}")
                print(f"    EN: {sample['en']}")

    rng = random.Random(args.seed)
    rng.shuffle(blind_entries)

    args.blind_out.parent.mkdir(parents=True, exist_ok=True)
    key_path = args.blind_out.with_suffix(".key.json")

    md_lines = [
        "# Phase 0 K3 — Blind Translation Evaluation Sheet",
        "",
        "Rate each item (`OK` / `BAD`) and mark `WRONG_ENTITY` if team/player/call is wrong or `INVENTED_EVENT` if a goal/penalty/card was hallucinated.",
        "",
        "| # | Portuguese (PT-PT) | English (EN-GB) | Rating | Error Tag |",
        "|---|---|---|---|---|",
    ]
    key_rows: list[dict[str, str | int]] = []
    for idx, item in enumerate(blind_entries, start=1):
        pt_esc = item["pt"].replace("|", "/")
        en_esc = item["en"].replace("|", "/")
        md_lines.append(f"| {idx} | {pt_esc} | {en_esc} | | |")
        key_rows.append({"id": idx, "model": item["model"], "preset": item["preset"], "mt_ms": item["mt_ms"]})

    args.blind_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    key_path.write_text(json.dumps(key_rows, indent=2), encoding="utf-8")
    print(f"\n[K3] Wrote blind evaluation sheet -> {args.blind_out}")
    print(f"[K3] Wrote hidden answer key      -> {key_path}")


if __name__ == "__main__":
    main()
