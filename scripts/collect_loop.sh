#!/usr/bin/env bash
# Collect GBFS snapshots every INTERVAL_S seconds for LOOP_MINUTES, committing each one to
# the `data` branch. Run by .github/workflows/collect.yml, which then starts its next run.
#   TOKEN=... GITHUB_REPOSITORY=owner/repo scripts/collect_loop.sh mobi
set -uo pipefail
systems=("$@"); [ ${#systems[@]} -eq 0 ] && systems=(mobi)
loop_minutes="${LOOP_MINUTES:-340}"
interval="${INTERVAL_S:-300}"
url="https://x-access-token:${TOKEN}@github.com/${GITHUB_REPOSITORY}.git"

if ! git clone --quiet --depth 1 --branch data "$url" store; then
  mkdir -p store && git -C store init --quiet -b data && git -C store remote add origin "$url"
fi
git -C store config user.name "github-actions[bot]"
git -C store config user.email "41898282+github-actions[bot]@users.noreply.github.com"

end=$(( $(date +%s) + loop_minutes * 60 ))
n=0
while [ "$(date +%s)" -lt "$end" ]; do
  started=$(date +%s)
  if PYTHONPATH=src python -m bikecast.collect "${systems[@]}" --root store; then
    git -C store add -A
    if ! git -C store diff --cached --quiet; then
      git -C store commit --quiet -m "snapshot $(date -u +%Y-%m-%dT%H:%MZ)"
      for i in 1 2 3; do
        git -C store push --quiet origin data && break
        git -C store pull --quiet --rebase origin data || true
        sleep 5
      done
    fi
    n=$((n + 1))
  else
    echo "collect failed; trying again next interval" >&2
  fi
  # sleep to the next interval boundary so snapshots stay evenly spaced
  sleep $(( interval - ( $(date +%s) - started ) % interval ))
done
echo "collected $n snapshots"
