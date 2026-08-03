#!/usr/bin/env bash
# Evalúa agent/ sobre los seeds fijos (eval_seeds.json) y escribe summary + análisis.
# Uso: eval.sh <label> [workers]   (corre en primer plano; usa nohup para background)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"; cd "$ROOT"
source venv/bin/activate
LABEL="${1:-variant}"; WORKERS="${2:-10}"
SEED_FILE="${SEED_FILE:-miner/state/eval_seeds.json}"
AGENT_SOURCE="${AGENT_SOURCE:-agent/}"
docker rm -f $(docker ps -aq --filter=name=swarm_eval_ 2>/dev/null) 2>/dev/null >/dev/null || true
swarm model package --source "$AGENT_SOURCE" --overwrite >/dev/null 2>&1 || { echo "package FAILED"; exit 1; }
ZIP="$ROOT/subnet/Submission/submission.zip"
rm -f "miner/state/${LABEL}_summary.json" "miner/state/${LABEL}_result.json"
swarm benchmark --model "$ZIP" --seed-file "$SEED_FILE" \
  --workers "$WORKERS" --relax-timeouts \
  --summary-json-out "miner/state/${LABEL}_summary.json" \
  > "miner/logs/${LABEL}.log" 2>&1
echo "=== $LABEL ==="
python miner/ralph/analyze_log.py "miner/logs/${LABEL}.log"
python miner/ralph/summary_to_result.py "miner/state/${LABEL}_summary.json" --label "$LABEL" --out "miner/state/${LABEL}_result.json"
cp "miner/state/${LABEL}_result.json" "miner/state/latest_result.json"
echo "--- compact result ---"
cat "miner/state/${LABEL}_result.json"
