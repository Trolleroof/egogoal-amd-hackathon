#!/usr/bin/env zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIBDIR="/Users/nikhi/.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/lib"

cd "$ROOT"
DYLD_FALLBACK_LIBRARY_PATH="$LIBDIR" .venv/bin/mjpython src/view_soccer_scene.py
