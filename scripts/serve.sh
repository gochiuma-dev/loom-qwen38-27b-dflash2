#!/usr/bin/env bash
# Launch loom-serve for a generated Qwen3.8-27B + DFlash 2 package.
# Usage:
#   ./scripts/serve.sh <model.json> [preset] [extra loom-serve flags...]
# Environment variables:
#   LOOM_DEVICE       (default: amdgpu://0?completion_spin_ns=4294967295)
#   LOOM_LISTEN       (default: 127.0.0.1:8080)
#   WEIGHT_SLAB_BYTES (default: 128mib)
#   STATE_SLAB_BYTES  (default: 16mib; use 8mib for ~170k context on 24 GiB VRAM)
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <path/to/model-x24.json> [preset=df192k-p512] [extra args...]" >&2
  exit 1
fi

MODEL_JSON="$1"
PRESET="${2:-df192k-p512}"
shift $(( $# >= 2 ? 2 : 1 ))

DEVICE="${LOOM_DEVICE:-amdgpu://0?completion_spin_ns=4294967295}"
LISTEN="${LOOM_LISTEN:-127.0.0.1:8080}"
WEIGHT_SLAB="${WEIGHT_SLAB_BYTES:-128mib}"
STATE_SLAB="${STATE_SLAB_BYTES:-16mib}"

exec loom-serve \
  --model="$MODEL_JSON" \
  --preset="$PRESET" \
  --device="$DEVICE" \
  --weight_slab_bytes="$WEIGHT_SLAB" \
  --state_slab_bytes="$STATE_SLAB" \
  --listen="$LISTEN" \
  "$@"
