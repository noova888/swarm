#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
cd "$ROOT"

REMOTE="${REMOTE:-root@207.180.245.67}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/swarm}"
POLL_SEC="${POLL_SEC:-60}"

required_remote=(
  "miner/state/champion_official_like_120_rng202606262215_summary.json"
  "miner/state/champion_official_like_120_rng202606262215_result.json"
  "miner/state/clutter_slow_v1_probe34_rng202606262215_summary.json"
  "miner/state/clutter_slow_v1_probe34_rng202606262215_result.json"
)

echo "watch_remote_gate: waiting for remote summaries..."
while true; do
  ready=1
  for path in "${required_remote[@]}"; do
    if ! ssh "$REMOTE" "test -s '$REMOTE_ROOT/$path'" >/dev/null 2>&1; then
      ready=0
      break
    fi
  done
  if [[ "$ready" == "1" ]]; then
    break
  fi
  sleep "$POLL_SEC"
done

echo "watch_remote_gate: copying results..."
scp \
  "$REMOTE:$REMOTE_ROOT/miner/state/champion_official_like_120_rng202606262215_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/champion_official_like_120_rng202606262215_result.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/clutter_slow_v1_probe34_rng202606262215_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/clutter_slow_v1_probe34_rng202606262215_result.json" \
  miner/state/ 2>/tmp/watch_remote_gate_scp.err || true

scp \
  "$REMOTE:$REMOTE_ROOT/miner/logs/champion_vs_stable_official_like_120_compare_waiter.log" \
  "$REMOTE:$REMOTE_ROOT/miner/logs/clutter_slow_v1_probe34_compare_waiter.log" \
  "$REMOTE:$REMOTE_ROOT/miner/logs/clutter_slow_v1_probe34_escalation_decision.json" \
  miner/logs/ 2>/tmp/watch_remote_gate_scp.err || true

scp \
  "$REMOTE:$REMOTE_ROOT/miner/state/forest_slow_v1_probe6_rng202606262215_summary.json" \
  "$REMOTE:$REMOTE_ROOT/miner/state/forest_slow_v1_probe6_rng202606262215_result.json" \
  miner/state/ 2>/dev/null || true

scp \
  "$REMOTE:$REMOTE_ROOT/miner/logs/forest_slow_v1_probe6_rng202606262215.log" \
  miner/logs/ 2>/dev/null || true

echo "watch_remote_gate: champion vs stable"
python miner/ralph/compare_seeds.py \
  miner/state/champion_official_like_120_rng202606262215_summary.json \
  miner/state/warehouse_anchor_hold_v1_official_like_120_rng202606262215_summary.json \
  --min-abs-delta 0.001 --top 120 \
  > miner/logs/local_champion_vs_stable_official_like_120_compare.log

echo "watch_remote_gate: submit gate audit"
python miner/ralph/check_submit_gate.py \
  --fixed-baseline-summary miner/state/champ_pair_citygate_summary.json \
  --fixed-candidate-summary miner/state/warehouse_anchor_hold_v1_full48_summary.json \
  --external-baseline-summary miner/state/champion_official_like_120_rng202606262215_summary.json \
  --external-candidate-summary miner/state/warehouse_anchor_hold_v1_official_like_120_rng202606262215_summary.json \
  --label warehouse_anchor_hold_v1_vs_champion120 \
  > miner/logs/local_submit_gate_audit.json || true

cat miner/logs/local_submit_gate_audit.json

echo "watch_remote_gate: clutter probe comparison"
python miner/ralph/compare_seeds.py \
  miner/state/warehouse_anchor_hold_v1_official_like_120_rng202606262215_summary.json \
  miner/state/clutter_slow_v1_probe34_rng202606262215_summary.json \
  --min-abs-delta 0.001 --top 120 \
  > miner/logs/local_clutter_slow_v1_probe34_compare.log

python miner/ralph/compare_results.py \
  miner/state/warehouse_anchor_hold_v1_official_like_120_rng202606262215_result.json \
  miner/state/clutter_slow_v1_probe34_rng202606262215_result.json \
  --baseline warehouse_anchor_hold_v1_official_like_120_rng202606262215 \
  > miner/logs/local_clutter_slow_v1_probe34_results_compare.log

python miner/ralph/should_escalate_probe.py \
  miner/state/warehouse_anchor_hold_v1_official_like_120_rng202606262215_summary.json \
  miner/state/clutter_slow_v1_probe34_rng202606262215_summary.json \
  > miner/logs/local_clutter_slow_v1_probe34_escalation_decision.json || true

cat miner/logs/local_clutter_slow_v1_probe34_escalation_decision.json
