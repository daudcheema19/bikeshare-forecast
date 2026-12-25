#!/usr/bin/env bash
# Collect GBFS snapshots every INTERVAL_S seconds for LOOP_MINUTES, committing each one to
# the `data` branch. Run by .github/workflows/collect.yml, which then starts its next run.
#   TOKEN=... GITHUB_REPOSITORY=owner/repo scripts/collect_loop.sh mobi
#
# With FORECAST=1 (and the models and trip files in data/), each snapshot is also turned into
# a forecast: latest.json is force-pushed as the single commit of the `live` branch (the map
# reads it; no history piles up) and a 15-minute archive goes to the data branch. Forecasting
# is best effort: if it fails, collection carries on.
set -uo pipefail
systems=("$@"); [ ${#systems[@]} -eq 0 ] && systems=(mobi)
loop_minutes="${LOOP_MINUTES:-340}"
interval="${INTERVAL_S:-300}"
# REMOTE_URL overrides the push target, for testing against a local bare repo.
url="${REMOTE_URL:-https://x-access-token:${TOKEN:-}@github.com/${GITHUB_REPOSITORY:-}.git}"

if ! git clone --quiet --depth 1 --branch data "$url" store; then
  mkdir -p store && git -C store init --quiet -b data && git -C store remote add origin "$url"
fi
git -C store config user.name "github-actions[bot]"
git -C store config user.email "41898282+github-actions[bot]@users.noreply.github.com"

forecast="${FORECAST:-0}"
if [ "$forecast" = 1 ] && ! python -m bikecast.forecast priors --store store; then
  echo "could not build forecast priors; collecting without forecasts" >&2
  forecast=0
fi

publish_live() {
  [ -f live/mobi/latest.json ] || return 0
  rm -rf live/.git
  git -C live init --quiet -b live
  git -C live add -A
  git -C live -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit --quiet -m "latest forecast $(date -u +%Y-%m-%dT%H:%MZ)"
  git -C live push --quiet --force "$url" live || echo "live push failed" >&2
}

end=$(( $(date +%s) + loop_minutes * 60 ))
n=0
while [ "$(date +%s)" -lt "$end" ]; do
  started=$(date +%s)
  if PYTHONPATH=src python -m bikecast.collect "${systems[@]}" --root store; then
    if [ "$forecast" = 1 ]; then
      python -m bikecast.forecast run --store store --live live && publish_live || echo "forecast failed" >&2
    fi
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
