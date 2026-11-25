#!/usr/bin/env bash
# Crash-safe Overnight End-Semester Pipeline:
#   1) Phase 1: Train 4 single-channel robust SAC defenses (sa_sac, delay_sac, dr_sac, drq_sac)
#   2) Phase 3: Train MC-SA (ours) + MC-SA Uncalibrated Ablation (mc_sa_uncal)
#   3) Phase 2: Evaluate all defenses + Clean SAC at calibrated 0.5x/1.0x/1.5x eps_50
#   4) Phase 4: Generate all End-Sem tables and figures
#
# Automatically skips any (defense, env, seed) whose final_model.zip already exists,
# so you can stop and resume safely at any time.
#
# Usage (from project root inside WSL):
#   bash scripts/run_overnight.sh
#   DEFENSES="sa_sac delay_sac" bash scripts/run_overnight.sh
set -e
source ~/rlenv/bin/activate
cd "$(dirname "$0")/.."

DEFENSES=${DEFENSES:-"sa_sac delay_sac dr_sac drq_sac mc_sa mc_sa_uncal"}
ENVS=${ENVS:-"Walker2d-v5 HalfCheetah-v5"}
SEEDS=${SEEDS:-"0 1 2"}
STEPS=${STEPS:-300000}
EVAL_EPISODES=${EVAL_EPISODES:-10}
mkdir -p logs

echo "=================================================================="
echo " End-Sem Overnight Pipeline started at $(date)"
echo " Defenses: $DEFENSES | Envs: $ENVS | Seeds: $SEEDS | Steps: $STEPS"
echo "=================================================================="

# ------------------------------------------------------------------
# Step 1 & 3: Training (6 parallel CPU jobs per defense batch)
# ------------------------------------------------------------------
for def in $DEFENSES; do
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Training defense: $def"
  pids=()
  for env in $ENVS; do
    for s in $SEEDS; do
      model_file="runs_robust/${def}/${env}/seed${s}/final_model.zip"
      if [ -f "$model_file" ]; then
        echo "  [skip] $model_file already exists"
        continue
      fi
      if [ "$def" = "mc_sa" ]; then
        python -m src.train_mcsa --env "$env" --seed "$s" --steps "$STEPS" --device cpu \
          > "logs/train_${def}_${env}_s${s}.log" 2>&1 &
      elif [ "$def" = "mc_sa_uncal" ]; then
        python -m src.train_mcsa --env "$env" --seed "$s" --steps "$STEPS" --uncalibrated --device cpu \
          > "logs/train_${def}_${env}_s${s}.log" 2>&1 &
      else
        python -m src.train_robust --defense "$def" --env "$env" --seed "$s" --steps "$STEPS" --device cpu \
          > "logs/train_${def}_${env}_s${s}.log" 2>&1 &
      fi
      pids+=($!)
    done
  done
  if [ ${#pids[@]} -gt 0 ]; then
    wait "${pids[@]}"
  fi
  echo "<<< [$(date +%H:%M:%S)] Finished defense: $def"
done

# ------------------------------------------------------------------
# Step 2: Cross-Channel Calibrated Evaluation (6 parallel jobs per defense)
# ------------------------------------------------------------------
echo ""
echo ">>> [$(date +%H:%M:%S)] Starting Phase 2 Cross-Channel Evaluation"
for def in clean $DEFENSES; do
  pids=()
  for env in $ENVS; do
    for s in $SEEDS; do
      python -m src.evaluate_transfer \
        --defense "$def" --env "$env" --seed "$s" \
        --episodes "$EVAL_EPISODES" --skip-existing \
        > "logs/eval_transfer_${def}_${env}_s${s}.log" 2>&1 &
      pids+=($!)
    done
  done
  if [ ${#pids[@]} -gt 0 ]; then
    wait "${pids[@]}"
  fi
  echo "  [evaluated] $def"
done

# ------------------------------------------------------------------
# Step 4: Analysis & Publication Figures
# ------------------------------------------------------------------
echo ""
echo ">>> [$(date +%H:%M:%S)] Generating End-Sem tables and figures"
python -m src.analyze_endsem

echo ""
echo "=================================================================="
echo " End-Sem Overnight Pipeline COMPLETED at $(date)"
echo "=================================================================="
