#!/usr/bin/env bash
# Phase 1: Train all 4 specialized single-channel robust SAC defenses.
# Runs 6 parallel CPU jobs (2 envs x 3 seeds) per defense.
# Usage (from project root inside WSL):
#   bash scripts/run_phase1.sh
#   DEFENSES="sa_sac delay_sac" bash scripts/run_phase1.sh
set -e
source ~/rlenv/bin/activate
cd "$(dirname "$0")/.."

DEFENSES=${DEFENSES:-"sa_sac delay_sac dr_sac drq_sac"}
ENVS=${ENVS:-"Walker2d-v5 HalfCheetah-v5"}
SEEDS=${SEEDS:-"0 1 2"}
STEPS=${STEPS:-300000}
mkdir -p logs

for def in $DEFENSES; do
  echo "=== Starting Phase 1 defense: $def ($ENVS | seeds: $SEEDS | steps: $STEPS) ==="
  for env in $ENVS; do
    for s in $SEEDS; do
      python -m src.train_robust \
        --defense "$def" \
        --env "$env" \
        --seed "$s" \
        --steps "$STEPS" \
        --device cpu \
        > "logs/train_${def}_${env}_s${s}.log" 2>&1 &
    done
  done
  wait
  echo "=== Finished defense: $def ==="
done
