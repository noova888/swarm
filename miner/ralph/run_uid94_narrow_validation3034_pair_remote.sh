#!/usr/bin/env bash
set -euo pipefail

cd /root/swarm
source venv/bin/activate

SEED_FILE="miner/state/validation120_rng2026063034_seeds.json"
TAG="validation120_rng2026063034"
WORKERS="${WORKERS:-5}"

for item in \
  "current_champion_238_mono:current_champion_238_mono.zip" \
  "current_champion_238_uid94_village_narrow_v1_manual:current_champion_238_uid94_village_narrow_v1_manual.zip"
do
  label="${item%%:*}_${TAG}"
  zip="${item##*:}"
  echo "START ${label} $(date -Is)"
  rm -f "miner/state/${label}_summary.json" "miner/logs/${label}.log"
  swarm benchmark \
    --model "miner/state/zips/${zip}" \
    --seed-file "$SEED_FILE" \
    --workers "$WORKERS" \
    --relax-timeouts \
    --summary-json-out "miner/state/${label}_summary.json" \
    > "miner/logs/${label}.log" 2>&1
  echo "DONE ${label} $(date -Is)"
done
