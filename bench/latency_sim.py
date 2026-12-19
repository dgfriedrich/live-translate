"""Latency and queue simulation for the live football translator plan.

Compares the original plan's chunking and catch-up rules with the three presets in plan v2.
Standard library only:  python3 latency_sim.py

These are ASSUMPTIONS, not measurements. Replace them with Phase 0 results:
  ASR  capture + streaming ASR delay after a word ends (mid-range of the original plan's table)
  TTS  synthesis time per phrase; JIT playback jitter buffer
  VOICE_WPS  English words per second at speed 1.0
  one English word per Portuguese word before shortening
  no GPU contention between the models (optimistic)
"""
import random
import statistics as st

ASR, TTS, JIT = 0.05 + 0.575, 0.095, 0.10
MATCH_S, SEEDS, TALK_SHARE = 6000, 20, 0.75


def commentary(rate, rng):
    """Words as [start, end, is_clause_end, pause_after]: bursts of 2-6 clauses of 4-14 words."""
    t, words = 0.0, []
    while t < MATCH_S:
        t0 = t
        for _ in range(rng.randint(2, 6)):
            n = rng.randint(4, 14)
            for k in range(n):
                s = t
                t += rng.uniform(0.6, 1.4) / rate
                words.append([s, t, k == n - 1, 0.0])
            p = rng.choice([0.0, 0.0, 0.15, 0.30, 0.45])
            words[-1][3] = p
            t += p
        gap = (t - t0) * (1 - TALK_SHARE) / TALK_SHARE * rng.uniform(0.5, 1.5)
        words[-1][3] += gap
        t += gap
    return words


def chunk(words, flush):
    """Phrases as (start, end, n_words, time_text_is_available)."""
    cur, out = [], []
    for w in words:
        cur.append(w)
        if flush(len(cur), cur[-1][1] - cur[0][0], w[2], w[3]):
            out.append((cur[0][0], cur[-1][1], len(cur), cur[-1][1] + ASR))
            cur = []
    return out


def original_flush(n, dur, clause_end, pause):
    return clause_end or pause >= 0.22 or n >= 9 or dur >= 1.1


def preset_flush(max_words, max_dur, min_words):
    return lambda n, dur, clause_end, pause: (
        (clause_end and (n >= min_words or pause >= 0.3)) or n >= max_words or dur >= max_dur)


def run_original(ph, wps, age_from):
    """Fixed 150 ms translation; speed by age; drop all but the newest phrase above 2.5 s."""
    ready, g = [], 0.0
    for p in ph:
        g = max(g, p[3]) + 0.15
        ready.append(g)
    i, q, free, t, dropped, fast, lag = 0, [], 0.0, 0.0, 0, 0, []
    ref = 0 if age_from == "start" else 1
    while i < len(ph) or q:
        t = max(free - TTS, t if q else ready[i])
        while i < len(ph) and ready[i] <= t:
            q.append(ph[i]); i += 1
        if not q:
            continue
        if t - q[0][ref] > 2.5 and len(q) > 1:
            dropped += sum(p[2] for p in q[:-1]); q = q[-1:]
        p = q.pop(0)
        age = t - p[ref]
        speed = 1.05 if age < 1.2 else 1.15 + 0.15 * (age - 1.2) if age < 2.2 else 1.30
        fast += p[2] if speed >= 1.15 else 0
        start = max(t + TTS + JIT, free)
        free = start + p[2] / (wps * speed)
        lag.append((start - p[1], start - p[0]))
    return lag, dropped, fast, 0


def run_v2(ph, wps, hard=8.0, max_merge=24):
    """Merge what is pending, shorten first, speed up second, drop only above `hard` seconds."""
    i, q, free, t, dropped, fast, short, lag = 0, [], 0.0, 0.0, 0, 0, 0, []
    while i < len(ph) or q:
        t = max(free - 0.35, t, 0 if q else ph[i][3])
        while i < len(ph) and ph[i][3] <= t:
            q.append(ph[i]); i += 1
        if not q:
            continue
        while len(q) > 1 and t - q[0][1] > hard:
            dropped += q.pop(0)[2]
        m = [q.pop(0)]
        while q and sum(p[2] for p in m) + q[0][2] <= max_merge:
            m.append(q.pop(0))
        n, age = sum(p[2] for p in m), t - m[0][1]
        budget = 1.0 if len(m) == 1 and age < 1.2 else 0.8 if age < 2.5 else 0.6
        speed = 1.0 if age < 1.2 else 1.1 if age < 2.5 else 1.2
        words = max(2, n * budget)
        short += n if budget < 1 else 0
        fast += n if speed >= 1.15 else 0
        mt = 0.08 + 0.012 * 1.4 * words
        start = max(t + mt + TTS + JIT, free)
        free = start + words / (wps * speed)
        lag.append((start - m[-1][1], start - m[0][0]))
        t = start
    return lag, dropped, fast, short


POLICIES = [
    ("original, age from phrase start", original_flush, lambda p, v: run_original(p, v, "start")),
    ("original, age from phrase end", original_flush, lambda p, v: run_original(p, v, "end")),
    ("v2 ultra    (1.1 s)", preset_flush(9, 1.1, 1), run_v2),
    ("v2 fast     (2.0 s)", preset_flush(7, 2.0, 3), run_v2),
    ("v2 balanced (3.5 s)", preset_flush(12, 3.5, 4), run_v2),
]


def pct(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


if __name__ == "__main__":
    print(f"{'policy':33s} voice  PT   words/ |  L_end (s)  | L_start (s) | dropped faster shortened")
    print(f"{'':33s} w/s   w/s  phrase |  p50   p95  |  p50   p95  |    %      %       %")
    for wps in (2.8, 2.4):
        for rate in (2.5, 3.0, 3.5):
            for name, flush, run in POLICIES:
                lag, sizes, tot, d, f, s = [], [], 0, 0, 0, 0
                for seed in range(SEEDS):
                    ph = chunk(commentary(rate, random.Random(seed * 7 + int(rate * 10))), flush)
                    a, b, c, e = run(ph, wps)
                    lag += a; d += b; f += c; s += e
                    sizes += [p[2] for p in ph]; tot += sum(p[2] for p in ph)
                e2, s2 = [x[0] for x in lag], [x[1] for x in lag]
                print(f"{name:33s} {wps:3.1f}  {rate:3.1f}  {st.median(sizes):4.0f}   | "
                      f"{pct(e2,.5):5.2f} {pct(e2,.95):5.2f} | {pct(s2,.5):5.2f} {pct(s2,.95):5.2f} | "
                      f"{100*d/tot:5.1f}  {100*f/tot:5.1f}   {100*s/tot:5.1f}")
