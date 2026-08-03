#!/usr/bin/env bash
# RALPH loop driver — Swarm SN124 miner.
# 1 sesión de Claude Code = 1 iteración. El estado vive en disco (miner/state/).
# Para deterministamente cuando agent/ supera TARGET, y entonces hace submit CON GATE.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
cd "$ROOT"

TARGET=${TARGET:-0.60}            # score objetivo (campeón ~0.51, UID48 ~0.576 → apunta alto)
MAX_ITERS=${MAX_ITERS:-40}
MODEL=${MODEL:-opus}
CONFIRM_SUBMIT=${CONFIRM_SUBMIT:-0}   # 1 = permite que el loop llame a submit.sh al alcanzar TARGET
HOTKEY=${HOTKEY:-miner1}

source "$ROOT/venv/bin/activate"
[ -f "$ROOT/miner/.env" ] && { set -a; . "$ROOT/miner/.env"; set +a; }
mkdir -p miner/logs miner/state

command -v claude >/dev/null || { echo "ERROR: Claude Code CLI no instalado/auth. Abortando."; exit 1; }
command -v jq     >/dev/null || { echo "ERROR: falta jq (apt install -y jq)."; exit 1; }

echo "RALPH start  TARGET=$TARGET  MAX_ITERS=$MAX_ITERS  model=$MODEL  $(date -u)"

for i in $(seq 1 "$MAX_ITERS"); do
  echo "================ RALPH iter $i / $MAX_ITERS  $(date -u) ================"

  # Una sesión de Claude Code. Lee el estado del disco por sí sola (contexto limpio).
  claude -p "$(cat "$ROOT/miner/ralph/PROMPT.md")" \
      --model "$MODEL" \
      --dangerously-skip-permissions \
      2>&1 | tee "miner/logs/iter_$(printf '%03d' "$i").log"

  # Parada DETERMINISTA: el agente escribe el score aquí; no confiamos en su autoevaluación textual.
  score=$(jq -r '.overall // 0' miner/state/latest_result.json 2>/dev/null || echo 0)
  echo ">>> iter $i overall=$score (target=$TARGET)"

  if awk "BEGIN{exit !($score+0 >= $TARGET+0)}"; then
    echo "🎯 TARGET alcanzado en iter $i (score=$score)."
    if [ "$CONFIRM_SUBMIT" = "1" ]; then
      echo "CONFIRM_SUBMIT=1 → lanzando submit con hotkey $HOTKEY (gate interno pedirá confirmación)."
      HOTKEY="$HOTKEY" "$ROOT/miner/ralph/submit.sh"
    else
      echo "Gate: CONFIRM_SUBMIT!=1. NO submiteo. Revisa agent/ y resultados y lanza:"
      echo "    HOTKEY=$HOTKEY $ROOT/miner/ralph/submit.sh"
    fi
    exit 0
  fi

  # Pausa entre iteraciones: evita spin si claude falla por rate-limit del plan Max.
  sleep "${ITER_SLEEP:-30}"
done

echo "Fin: $MAX_ITERS iteraciones sin alcanzar $TARGET. Mejor estado en agent/ (ver results.csv)."
