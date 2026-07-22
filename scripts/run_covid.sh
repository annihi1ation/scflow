#!/usr/bin/env bash
# Serial runner: flow-matching pretraining -> RL post-training, on one GPU.
#
# Usage:
#   scripts/run_covid.sh [DATASET] [DEVICE] [METRIC]
#
# Example:
#   scripts/run_covid.sh covid cuda:0 edistance
#
# Expects the dataset to already exist under $SCFLOW_DATA_ROOT (default ./data);
# build it first with `python scripts/build_covid_dataset.py`.
#
# pipefail ensures post-training only starts if pretraining succeeds.
set -euo pipefail

DATASET="${1:-covid}"
DEVICE="${2:-cuda:0}"
METRIC="${3:-edistance}"

: "${SCFLOW_OUTPUT_ROOT:=results}"
export SCFLOW_OUTPUT_ROOT

LOG_DIR="${SCFLOW_OUTPUT_ROOT}/${DATASET}/iid/all/logs"
mkdir -p "$LOG_DIR"
LOG="${LOG_DIR}/run_$(date +%Y%m%d_%H%M%S).log"

echo "[$(date)] PRETRAIN start (${DATASET} iid, ${DEVICE})" | tee -a "$LOG"
scflow train --data "$DATASET" --task_type iid --device "$DEVICE" \
    --epochs 1000 --seed 42 2>&1 | tee -a "$LOG"

echo "[$(date)] POST-TRAIN (rl apply, metric=${METRIC}) start" | tee -a "$LOG"
scflow rl apply --metric "$METRIC" --data "$DATASET" --task_type iid \
    --device "$DEVICE" --num_steps 500 --seed 42 2>&1 | tee -a "$LOG"

echo "[$(date)] ALL DONE" | tee -a "$LOG"
