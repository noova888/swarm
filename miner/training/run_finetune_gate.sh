#!/usr/bin/env bash
# Orquesta un experimento de fine-tuning del campeón y su gate de benchmark.
# Por defecto:
#   1) entrena un candidato nuevo en miner/training/out/<label>.pt
#   2) sustituye TEMPORALMENTE agent/model.pt
#   3) corre benchmark con los 48 seeds fijos
#   4) extrae resultado compacto y restaura el campeón
#
# Uso:
#   miner/training/run_finetune_gate.sh <label>
#
# Variables útiles:
#   DATA_GLOB='miner/training/data/appr_*.npz'
#   DEVICE=cuda EPOCHS=3 TRAIN_SAMPLES=8192 VAL_SAMPLES=1024 TARGET_VISIBLE_FRAC=0.5
#   WORKERS=5 KEEP_AGENT_MODEL=0 SKIP_TRAIN=0 SKIP_EVAL=0
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
cd "$ROOT"

LABEL="${1:-}"
[ -n "$LABEL" ] || { echo "usage: $0 <label>"; exit 2; }

source "$ROOT/venv/bin/activate"

DATA_GLOB="${DATA_GLOB:-miner/training/data/appr_*.npz}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-3}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-8192}"
VAL_SAMPLES="${VAL_SAMPLES:-1024}"
TARGET_VISIBLE_FRAC="${TARGET_VISIBLE_FRAC:-0.5}"
ACCUM_STEPS="${ACCUM_STEPS:-32}"
LR="${LR:-3e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-6}"
TRAIN_PREFIXES="${TRAIN_PREFIXES:-gold_detector_2}"
DISTILL_WEIGHT="${DISTILL_WEIGHT:-0.05}"
POS_WEIGHT="${POS_WEIGHT:-1.0}"
WORKERS="${WORKERS:-5}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
KEEP_AGENT_MODEL="${KEEP_AGENT_MODEL:-0}"
BASELINE_MACRO="${BASELINE_MACRO:-0.4784}"
WIN_DELTA="${WIN_DELTA:-0.012}"

OUT_DIR="${OUT_DIR:-miner/training/out}"
MODEL_OUT="${MODEL_OUT:-$OUT_DIR/${LABEL}.pt}"
TRAIN_LOG="${TRAIN_LOG:-miner/logs/${LABEL}_train.log}"
RESULT_JSON="${RESULT_JSON:-miner/state/${LABEL}_result.json}"
BACKUP_MODEL="${OUT_DIR}/${LABEL}.agent_backup.pt"

mkdir -p "$OUT_DIR" miner/logs miner/state

restore_agent_model() {
  if [ -f "$BACKUP_MODEL" ]; then
    cp "$BACKUP_MODEL" agent/model.pt
  fi
}

cleanup() {
  if [ "$KEEP_AGENT_MODEL" != "1" ]; then
    restore_agent_model
  fi
}

trap cleanup EXIT

if [ "$SKIP_TRAIN" != "1" ]; then
  echo "[train] label=$LABEL data=$DATA_GLOB device=$DEVICE out=$MODEL_OUT"
  python miner/training/finetune_champion_detector.py \
    --data "$DATA_GLOB" \
    --device "$DEVICE" \
    --epochs "$EPOCHS" \
    --train-samples "$TRAIN_SAMPLES" \
    --val-samples "$VAL_SAMPLES" \
    --target-visible-frac "$TARGET_VISIBLE_FRAC" \
    --accum-steps "$ACCUM_STEPS" \
    --lr "$LR" \
    --weight-decay "$WEIGHT_DECAY" \
    --train-prefixes "$TRAIN_PREFIXES" \
    --distill-weight "$DISTILL_WEIGHT" \
    --pos-weight "$POS_WEIGHT" \
    --out "$MODEL_OUT" \
    >"$TRAIN_LOG" 2>&1
  echo "[train] done -> $MODEL_OUT"
else
  echo "[train] skipped"
fi

[ -f "$MODEL_OUT" ] || { echo "missing candidate model: $MODEL_OUT"; exit 1; }
[ -f agent/model.pt ] || { echo "missing current agent/model.pt"; exit 1; }

cp agent/model.pt "$BACKUP_MODEL"
cp "$MODEL_OUT" agent/model.pt
echo "[swap] candidate model installed into agent/model.pt"

if [ "$SKIP_EVAL" != "1" ]; then
  echo "[eval] label=$LABEL workers=$WORKERS"
  bash miner/ralph/eval.sh "$LABEL" "$WORKERS"
  [ -f "$RESULT_JSON" ] || { echo "missing compact result: $RESULT_JSON"; exit 1; }
  echo "[eval] compact result:"
  cat "$RESULT_JSON"
  python - <<PY
import json
baseline = float("$BASELINE_MACRO")
win_delta = float("$WIN_DELTA")
with open("$RESULT_JSON") as fh:
    result = json.load(fh)
score = float(result["overall"])
print(f"[gate] macro={score:.4f}  delta_vs_baseline={score-baseline:+.4f}  target_win={baseline+win_delta:.4f}")
PY
else
  echo "[eval] skipped"
fi

if [ "$KEEP_AGENT_MODEL" = "1" ]; then
  rm -f "$BACKUP_MODEL"
  trap - EXIT
  echo "[done] candidate kept in agent/model.pt"
else
  restore_agent_model
  rm -f "$BACKUP_MODEL"
  trap - EXIT
  echo "[done] champion restored in agent/model.pt"
fi
