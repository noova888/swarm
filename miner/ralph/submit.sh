#!/usr/bin/env bash
# Submit ON-CHAIN del modelo de agent/ a Swarm SN124. ONE-SHOT POR HOTKEY — irreversible.
# Gate manual: pide confirmación escrita antes de gastar la hotkey.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
cd "$ROOT"
source "$ROOT/venv/bin/activate"

HOTKEY=${HOTKEY:-miner1}
COLDKEY=${COLDKEY:-swarm}
NETUID=124
GITHUB_URL=${GITHUB_URL:-}     # repo público con README exacto + submission.zip

echo "=== SUBMIT SN124 — hotkey=$HOTKEY coldkey=$COLDKEY ==="
echo "Recordatorio: UNA hotkey = UN modelo de por vida. Esto NO se puede deshacer."

# 1) Verificación local previa
swarm model package --source agent/
swarm model verify  --model Submission/submission.zip
echo "Último score local:"; cat miner/state/latest_result.json 2>/dev/null || echo "  (sin latest_result.json)"

# 2) Checks de pre-vuelo
[ -n "$GITHUB_URL" ] || { echo "ERROR: exporta GITHUB_URL=https://github.com/TU/REPO (repo público, README exacto, submission.zip subido)"; exit 1; }
if [ ! -d "$HOME/.bittensor/wallets/$COLDKEY/hotkeys" ] || [ ! -e "$HOME/.bittensor/wallets/$COLDKEY/hotkeys/$HOTKEY" ]; then
  echo "ERROR: no encuentro la hotkey '$HOTKEY' en ~/.bittensor/wallets/$COLDKEY/hotkeys/."
  echo "Copia SOLO la hotkey desde el laptop (no la coldkey) o ejecuta el submit desde el laptop."
  exit 1
fi

# 3) GATE manual
read -r -p "Escribe 'SUBMIT $HOTKEY' para confirmar el envío on-chain: " ANS
[ "$ANS" = "SUBMIT $HOTKEY" ] || { echo "Cancelado."; exit 1; }

# 4) Commit on-chain
python "$ROOT/subnet/neurons/miner.py" \
    --netuid "$NETUID" \
    --subtensor.network finney \
    --wallet.name "$COLDKEY" \
    --wallet.hotkey "$HOTKEY" \
    --github_url "$GITHUB_URL"

echo "✓ Commit enviado. Sigue el estado en https://swarm124.com/benchmark"
echo "Para seguir mejorando: usa la OTRA hotkey (one-shot) y relanza el loop desde miner/state/best_agent/."
