#!/usr/bin/env bash
# =============================================================================
# PLUME -- the deployed recipe.
#
# This is the exact configuration behind every number reported in the paper:
# both halves of the decision state are built and transferred, the correction
# head is composition-gated, and the ordered mixture is supervised densely.
#
# Knobs:  SEED (default 20260702) | EPOCHS | BATCH_SIZE | LNT | DATA_ROOT
#
#   bash configs/train_plume.sh                     # single GPU
#   SEED=20260703 bash configs/train_plume.sh       # another seed
#   LAUNCH="torchrun --standalone --nproc_per_node=4" bash configs/train_plume.sh
#
# Batch size and max-samples stay GLOBAL under torchrun.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

SEED=${SEED:-20260702}
LNT=${LNT:-0.1}                  # dense uncertainty supervision against the CMAQ teacher
EXP=${EXP:-plume_s${SEED}}
DATA_ROOT=${DATA_ROOT:-data}

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

${LAUNCH:-python} train.py \
  --exp-name "${EXP}" --model lead_film_dilated \
  --cmaq-root "${DATA_ROOT}/cmaq_asia_1h_0p25" \
  --obs-root  "${DATA_ROOT}/obs_asia_1h_0p25" \
  --causal-student --lambda-teacher 0.3 \
  --pollutants pm2p5,pm10 \
  --train-start 2016010100 --train-end 2022123123 \
  --val-start   2023010100 --val-end   2023123123 \
  --step-hours 6 --max-lead-steps 20 \
  --epochs ${EPOCHS:-8} --batch-size ${BATCH_SIZE:-12} \
  --num-workers ${NUM_WORKERS:-8} --max-train-samples ${MAX_TRAIN_SAMPLES:-100000} \
  \
  `# ---- trunk: lead-conditioned FiLM dilated residual + ASPP ----` \
  --width 192 --blocks 12 --dropout 0.05 \
  --lr 3.5e-4 --weight-decay 1e-4 --grad-clip 1.0 \
  --warmup-epochs 2 --warmup-start-factor 0.1 \
  --ema --ema-decay 0.999 \
  --bounded-residual --residual-scale-init 0.3 \
  \
  `# ---- inputs: fused analysis anchor + speciated aerosol + gas + motion ----` \
  --fused-init --init-species --init-gas --flow-prompt \
  --init-phase-jitter --init-phase-jitter-p 0.5 \
  --augment --noise-sigma 0.02 --hist-drop-p 0.05 --chan-drop-p 0.05 \
  \
  `# ---- correction state: typed bounded ladder, composition-gated ----` \
  --action-head --action-levels v2 --action-scale-init 0.4 \
  --gated-action \
  --lambda-regime 0.05 \
  --lambda-action-prior 0.01 --lambda-action-entropy 0.0 \
  --lambda-action-distill 0.3 --lambda-action-natural 0.05 \
  \
  `# ---- ordered uncertainty state: two-component mixture ----` \
  --unc-mdn --mdn-decision margin \
  --lambda-nll 0.3 --lambda-brier 0.05 --lambda-nll-teacher ${LNT} \
  \
  `# ---- one-hop transfer of the decision state ----` \
  --action-feedback --action-feedback-mode rand --lambda-action-consist 0.05 \
  --transfer-uncertainty --uncertainty-feedback-mode mdnstate6 \
  \
  `# ---- event shaping ----` \
  --event-weight 6.0 --korea-event-weight 1.0 --mam-event-weight 1.5 \
  --lambda-event 0.3 --lambda-far 0.0 --lambda-far-prob 0.1 \
  --event-bce-region-weight --far-prob-kr-relax 0.30 \
  --lambda-pm10-underbias 0.05 \
  --lambda-soft-f1 0.3 --tversky-alpha 0.45 --tversky-beta 0.55 --softf1-temp 3.0 \
  --lambda-resid-mag 0.001 --lambda-resid-smooth 0.005 \
  \
  --seed ${SEED} \
  --viz-style continuous --vis-dates-per-month 2 --val-batch-size 64 \
  ${EXTRA_ARGS:-}
