#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${TRANSPROBE_PYTHON:-python}"
if [[ "${1:-}" != "--execute" ]]; then
  echo 'Plan only. Add --execute to actually train/evaluate after environment/data/CLIP setup.'
  for stage in preflight base static detection replay_check controls evaluate report; do
    "$PYTHON" scripts/run_stage.py "$stage"
  done
  exit 0
fi
"$PYTHON" scripts/check_package.py --runtime --weights
"$PYTHON" scripts/prepare.py --check-data
for stage in preflight base static detection replay_check controls evaluate report; do
  "$PYTHON" scripts/run_stage.py "$stage" --execute
done
