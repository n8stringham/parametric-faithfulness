#!/bin/bash

# -----------------------------
# CONFIG: MODELS & DATASETS
# -----------------------------
models=(
  "mistralai/Mistral-7B-Instruct-v0.2"
)

datasets=(
  "arc-challenge"
)

# -----------------------------
# LEARNING RATE SWEEPS
# -----------------------------
# LLaMA learning rates
llama_lrs=(
  "5e-6"
  "1e-5"
  "5e-5"
  "0.0001"
)

# Mistral learning rates
mistral_lrs=(
  "1e-6"
  "3e-6"
  "5e-6"
  "1e-5"
  "3e-5"
)

slurm_script="run_FUR_sanity.sh"
MODEL="meta-llama/Llama-3.2-3B-Instruct"
DATASET="openbook"
LR="3e-5"
      
jobname="test_$(basename $MODEL)_${DATASET}_lr${LR}"

echo "Submitting job: $jobname"
echo "  model: $MODEL"
echo "  dataset: $DATASET"
echo "  lr: $LR"

sbatch \
  --job-name="${jobname}" \
  --export=MODEL_NAME="${model}",DATASET="${dataset}",LR="${lr}" \
  "$slurm_script"
    
