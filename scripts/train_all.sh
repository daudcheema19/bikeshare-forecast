#!/usr/bin/env bash
# Rebuild features, smoke-test the model code on a small sample, then train and evaluate.
# Keeps the Mac awake for the duration (caffeinate) and logs to data/logs/.
#   scripts/train_all.sh divvy
set -euo pipefail
system="${1:-divvy}"
cd "$(dirname "$0")/.."
mkdir -p data/logs
log="data/logs/train_all-${system}-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$log") 2>&1
echo "log: $log"
stamp() { echo "[$(date '+%H:%M:%S')] $*"; }

stamp "build features"
caffeinate -i -s uv run python -m bikecast.build "$system"

stamp "smoke test on a small sample"
smoke="$(mktemp -d)"
caffeinate -i -s uv run python -m bikecast.model "$system" --train-rows 2e5 --val-rows 1e5 --test-rows 2e5 \
  --root data --reports "$smoke" > "$smoke/smoke.log" 2>&1 || { tail -40 "$smoke/smoke.log"; stamp "SMOKE TEST FAILED"; exit 1; }
rm -rf data/models/"$system"  # the smoke run saved small models; the real run must retrain
stamp "smoke test passed"

stamp "train and evaluate"
caffeinate -i -s uv run python -m bikecast.model "$system"
stamp "done"
