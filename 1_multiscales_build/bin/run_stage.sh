#!/usr/bin/env bash
set -euo pipefail
STAGE=${1:?Usage: run_stage.sh <stage> [config]}
CONFIG=${2:-config/config.yaml}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
python -m multiplex_pipeline.cli "$STAGE" --config "$CONFIG"
