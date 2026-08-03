#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
cd "$ROOT"

REMOTE="${REMOTE:-root@207.180.245.67}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/swarm}"
BASELINE_LABEL="${BASELINE_LABEL:-champion_repeat120_rng202606270420}"
CANDIDATE_LABEL="${CANDIDATE_LABEL:-clutter_slow_v1_repeat120_rng202606270420}"
SEED_FILE="${SEED_FILE:-miner/state/official_like_120_rng202606270420_seeds.json}"
POLL_SEC="${POLL_SEC:-60}"

echo "watch_repeat120: waiting for baseline $BASELINE_LABEL"
while ! ssh "$REMOTE" "test -s '$REMOTE_ROOT/miner/state/${BASELINE_LABEL}_summary.json' -a -s '$REMOTE_ROOT/miner/state/${BASELINE_LABEL}_result.json'" >/dev/null 2>&1; do
  sleep "$POLL_SEC"
done

echo "watch_repeat120: launching candidate $CANDIDATE_LABEL"
ssh "$REMOTE" "cd '$REMOTE_ROOT' && if ps -eo pid,args | awk '/venv\\/bin\\/swarm benchmark/ {found=1} END {exit found ? 0 : 1}'; then echo active_real_benchmark; exit 2; fi; source venv/bin/activate && SEED_FILE='$SEED_FILE' AGENT_SOURCE=miner/variants/clutter_slow_v1 nohup bash miner/ralph/eval.sh '$CANDIDATE_LABEL' 5 > 'miner/logs/${CANDIDATE_LABEL}_runner.log' 2>&1 & echo \$!"

echo "watch_repeat120: waiting for candidate $CANDIDATE_LABEL"
while ! ssh "$REMOTE" "test -s '$REMOTE_ROOT/miner/state/${CANDIDATE_LABEL}_summary.json' -a -s '$REMOTE_ROOT/miner/state/${CANDIDATE_LABEL}_result.json'" >/dev/null 2>&1; do
  sleep "$POLL_SEC"
done

echo "watch_repeat120: copying results"
scp \
  "$REMOTE:$REMOTE_ROOT/miner/state/${BASELINE_LABEL}_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/${BASELINE_LABEL}_result.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/${CANDIDATE_LABEL}_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/${CANDIDATE_LABEL}_result.json" \
  miner/state/

scp "$REMOTE:$REMOTE_ROOT/miner/logs/${BASELINE_LABEL}.log" miner/logs/ 2>/dev/null || true
scp "$REMOTE:$REMOTE_ROOT/miner/logs/${CANDIDATE_LABEL}.log" miner/logs/ 2>/dev/null || true

python miner/ralph/compare_seeds.py \
  "miner/state/${BASELINE_LABEL}_summary.json" \
  "miner/state/${CANDIDATE_LABEL}_summary.json" \
  --min-abs-delta 0.001 --top 160 \
  > "miner/logs/local_${CANDIDATE_LABEL}_compare_vs_${BASELINE_LABEL}.log"

python miner/ralph/check_submit_gate.py \
  --fixed-baseline-summary miner/state/champ_pair_citygate_summary.json \
  --fixed-candidate-summary miner/state/warehouse_anchor_hold_v1_full48_summary.json \
  --external-baseline-summary "miner/state/${BASELINE_LABEL}_summary.json" \
  --external-candidate-summary "miner/state/${CANDIDATE_LABEL}_summary.json" \
  --label "$CANDIDATE_LABEL" \
  > "miner/logs/local_${CANDIDATE_LABEL}_submit_gate_audit.json" || true

cat "miner/logs/local_${CANDIDATE_LABEL}_submit_gate_audit.json"
