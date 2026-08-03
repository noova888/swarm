#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
cd "$ROOT"

REMOTE="${REMOTE:-root@207.180.245.67}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/swarm}"
LABEL="${LABEL:-clutter_slow_v1_official_like_120_rng202606262215}"
REPEAT_LABEL="${REPEAT_LABEL:-clutter_slow_v1_repeat120_rng202606270420}"
REPEAT_BASELINE_LABEL="${REPEAT_BASELINE_LABEL:-champion_repeat120_rng202606270420}"
REPEAT_SEED_FILE="${REPEAT_SEED_FILE:-miner/state/official_like_120_rng202606270420_seeds.json}"
AUTO_REPEAT="${AUTO_REPEAT:-1}"
FALLBACK_LABEL="${FALLBACK_LABEL:-forest_slow_v2_probe9_rng202606262215}"
FALLBACK_SEED_FILE="${FALLBACK_SEED_FILE:-miner/state/forest_slow_v2_probe9_rng202606262215_seeds.json}"
AUTO_FALLBACK="${AUTO_FALLBACK:-1}"
POLL_SEC="${POLL_SEC:-60}"

echo "watch_clutter120: waiting for $LABEL"
while ! ssh "$REMOTE" "test -s '$REMOTE_ROOT/miner/state/${LABEL}_summary.json' -a -s '$REMOTE_ROOT/miner/state/${LABEL}_result.json'" >/dev/null 2>&1; do
  sleep "$POLL_SEC"
done

echo "watch_clutter120: copying results"
scp \
  "$REMOTE:$REMOTE_ROOT/miner/state/${LABEL}_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/${LABEL}_result.json" \
  miner/state/

scp "$REMOTE:$REMOTE_ROOT/miner/logs/${LABEL}.log" miner/logs/ 2>/dev/null || true

echo "watch_clutter120: comparing vs stable"
python miner/ralph/compare_seeds.py \
  miner/state/warehouse_anchor_hold_v1_official_like_120_rng202606262215_summary.json \
  "miner/state/${LABEL}_summary.json" \
  --min-abs-delta 0.001 --top 160 \
  > "miner/logs/local_${LABEL}_compare_vs_stable.log"

echo "watch_clutter120: comparing vs champion"
python miner/ralph/compare_seeds.py \
  miner/state/champion_official_like_120_rng202606262215_summary.json \
  "miner/state/${LABEL}_summary.json" \
  --min-abs-delta 0.001 --top 160 \
  > "miner/logs/local_${LABEL}_compare_vs_champion.log"

echo "watch_clutter120: submit gate audit"
python miner/ralph/check_submit_gate.py \
  --fixed-baseline-summary miner/state/champ_pair_citygate_summary.json \
  --fixed-candidate-summary miner/state/warehouse_anchor_hold_v1_full48_summary.json \
  --external-baseline-summary miner/state/champion_official_like_120_rng202606262215_summary.json \
  --external-candidate-summary "miner/state/${LABEL}_summary.json" \
  --label "$LABEL" \
  > "miner/logs/local_${LABEL}_submit_gate_audit.json" || true

cat "miner/logs/local_${LABEL}_submit_gate_audit.json"

if [[ "$AUTO_REPEAT" != "1" ]]; then
  exit 0
fi

decision="$(python - <<PY
import json
from pathlib import Path
path = Path("miner/logs/local_${LABEL}_submit_gate_audit.json")
print(json.loads(path.read_text()).get("decision", "HOLD"))
PY
)"

if [[ "$decision" != "PASS_NUMERIC_GATE" ]]; then
  echo "watch_clutter120: repeat not launched because decision=$decision"
  if [[ "$AUTO_FALLBACK" != "1" ]]; then
    exit 0
  fi
  echo "watch_clutter120: launching fallback $FALLBACK_LABEL"
  ssh "$REMOTE" "cd '$REMOTE_ROOT' && if ps -eo pid,args | awk '/venv\\/bin\\/swarm benchmark/ {found=1} END {exit found ? 0 : 1}'; then echo active_real_benchmark; exit 2; fi; source venv/bin/activate && SEED_FILE='$FALLBACK_SEED_FILE' AGENT_SOURCE=miner/variants/forest_slow_v2 nohup bash miner/ralph/eval.sh '$FALLBACK_LABEL' 5 > 'miner/logs/${FALLBACK_LABEL}_runner.log' 2>&1 & echo \$!"
  echo "watch_clutter120: waiting for fallback $FALLBACK_LABEL"
  while ! ssh "$REMOTE" "test -s '$REMOTE_ROOT/miner/state/${FALLBACK_LABEL}_summary.json' -a -s '$REMOTE_ROOT/miner/state/${FALLBACK_LABEL}_result.json'" >/dev/null 2>&1; do
    sleep "$POLL_SEC"
  done
  scp \
    "$REMOTE:$REMOTE_ROOT/miner/state/${FALLBACK_LABEL}_summary.json" \
    "$REMOTE:$REMOTE_ROOT/miner/state/${FALLBACK_LABEL}_result.json" \
    miner/state/
  scp "$REMOTE:$REMOTE_ROOT/miner/logs/${FALLBACK_LABEL}.log" miner/logs/ 2>/dev/null || true
  python miner/ralph/compare_seeds.py \
    miner/state/warehouse_anchor_hold_v1_official_like_120_rng202606262215_summary.json \
    "miner/state/${FALLBACK_LABEL}_summary.json" \
    --min-abs-delta 0.001 --top 80 \
    > "miner/logs/local_${FALLBACK_LABEL}_compare_vs_stable.log"
  exit 0
fi

echo "watch_clutter120: launching repeat $REPEAT_LABEL"
ssh "$REMOTE" "cd '$REMOTE_ROOT' && if ps -eo pid,args | awk '/venv\\/bin\\/swarm benchmark/ {found=1} END {exit found ? 0 : 1}'; then echo active_real_benchmark; exit 2; fi; source venv/bin/activate && SEED_FILE='$REPEAT_SEED_FILE' AGENT_SOURCE=champion nohup bash miner/ralph/eval.sh '$REPEAT_BASELINE_LABEL' 5 > 'miner/logs/${REPEAT_BASELINE_LABEL}_runner.log' 2>&1 & echo \$!"

echo "watch_clutter120: waiting for repeat baseline $REPEAT_BASELINE_LABEL"
while ! ssh "$REMOTE" "test -s '$REMOTE_ROOT/miner/state/${REPEAT_BASELINE_LABEL}_summary.json' -a -s '$REMOTE_ROOT/miner/state/${REPEAT_BASELINE_LABEL}_result.json'" >/dev/null 2>&1; do
  sleep "$POLL_SEC"
done

echo "watch_clutter120: launching repeat candidate $REPEAT_LABEL"
ssh "$REMOTE" "cd '$REMOTE_ROOT' && if ps -eo pid,args | awk '/venv\\/bin\\/swarm benchmark/ {found=1} END {exit found ? 0 : 1}'; then echo active_real_benchmark; exit 2; fi; source venv/bin/activate && SEED_FILE='$REPEAT_SEED_FILE' AGENT_SOURCE=miner/variants/clutter_slow_v1 nohup bash miner/ralph/eval.sh '$REPEAT_LABEL' 5 > 'miner/logs/${REPEAT_LABEL}_runner.log' 2>&1 & echo \$!"

echo "watch_clutter120: waiting for repeat $REPEAT_LABEL"
while ! ssh "$REMOTE" "test -s '$REMOTE_ROOT/miner/state/${REPEAT_LABEL}_summary.json' -a -s '$REMOTE_ROOT/miner/state/${REPEAT_LABEL}_result.json'" >/dev/null 2>&1; do
  sleep "$POLL_SEC"
done

echo "watch_clutter120: copying repeat results"
scp \
  "$REMOTE:$REMOTE_ROOT/miner/state/${REPEAT_BASELINE_LABEL}_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/${REPEAT_BASELINE_LABEL}_result.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/${REPEAT_LABEL}_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/${REPEAT_LABEL}_result.json" \
  miner/state/

scp "$REMOTE:$REMOTE_ROOT/miner/logs/${REPEAT_BASELINE_LABEL}.log" miner/logs/ 2>/dev/null || true
scp "$REMOTE:$REMOTE_ROOT/miner/logs/${REPEAT_LABEL}.log" miner/logs/ 2>/dev/null || true

echo "watch_clutter120: comparing repeat"
python miner/ralph/compare_seeds.py \
  "miner/state/${REPEAT_BASELINE_LABEL}_summary.json" \
  "miner/state/${REPEAT_LABEL}_summary.json" \
  --min-abs-delta 0.001 --top 160 \
  > "miner/logs/local_${REPEAT_LABEL}_compare_vs_${REPEAT_BASELINE_LABEL}.log"

python miner/ralph/check_submit_gate.py \
  --fixed-baseline-summary miner/state/champ_pair_citygate_summary.json \
  --fixed-candidate-summary miner/state/warehouse_anchor_hold_v1_full48_summary.json \
  --external-baseline-summary "miner/state/${REPEAT_BASELINE_LABEL}_summary.json" \
  --external-candidate-summary "miner/state/${REPEAT_LABEL}_summary.json" \
  --label "$REPEAT_LABEL" \
  > "miner/logs/local_${REPEAT_LABEL}_submit_gate_audit.json" || true

cat "miner/logs/local_${REPEAT_LABEL}_submit_gate_audit.json"
