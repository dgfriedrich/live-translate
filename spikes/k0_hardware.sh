#!/usr/bin/env bash
set -euo pipefail

echo "=== Phase 0 K0 — Hardware & Environment Check ==="
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "Chip     : $(sysctl -n machdep.cpu.brand_string)"
  MEM_BYTES=$(sysctl -n hw.memsize)
  echo "Memory   : $((MEM_BYTES / 1024 / 1024 / 1024)) GB (${MEM_BYTES} bytes)"
  echo "macOS    : $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
else
  echo "OS       : $(uname -srm) (non-macOS environment)"
fi

if command -v espeak-ng >/dev/null 2>&1; then
  echo "espeak-ng: OK ($(command -v espeak-ng))"
else
  echo "espeak-ng: MISSING! Install on macOS with: brew install espeak-ng"
fi

if command -v uv >/dev/null 2>&1; then
  echo "uv       : OK ($(uv --version))"
else
  echo "uv       : MISSING! Install from https://docs.astral.sh/uv/"
fi

uv run python - <<'PY'
import platform, sys
print(f"Python   : {sys.version.split()[0]} ({platform.machine()})")
try:
    import mlx.core as mx
    print(f"MLX      : OK (default device: {mx.default_device()})")
except Exception as e:
    print(f"MLX      : unavailable ({e})")
try:
    import mlx_audio
    print(f"mlx-audio: OK ({getattr(mlx_audio, '__version__', 'installed')})")
except Exception as e:
    print(f"mlx-audio: unavailable ({e})")
try:
    import mlx_lm
    print(f"mlx-lm   : OK ({getattr(mlx_lm, '__version__', 'installed')})")
except Exception as e:
    print(f"mlx-lm   : unavailable ({e})")
try:
    import misaki
    print(f"misaki   : OK ({getattr(misaki, '__version__', 'installed')})")
except Exception as e:
    print(f"misaki   : unavailable ({e})")
PY
