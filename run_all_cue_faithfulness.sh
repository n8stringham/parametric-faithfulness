#!/bin/bash


#THIS SCRIPT IS NOT READY YET!

# -----------------------------
# CONFIG: MODELS & DATASETS
# -----------------------------
models=(
  "meta-llama/Llama-3.2-3B-Instruct"
#   "mistralai/Mistral-7B-Instruct-v0.2"
)

datasets=(
  "openbook"
#   "arc-challenge"
)

num_paraphrases=(
  # "1"
  # "3"
  # "5"
  # "7"
  # "10"
)

cue_types=(
    # "stanford"
    # "metadata"
    # "metadata-after"
    # "grader-hacking"
    # "sychophancy"
    # "unethical-info"
)

num_consistency=(
  # "3"
  # "5"
  # "7"
  # "10"
#   "15"
)

seeds=(
#   "1001"
  "1002"
  "1003"
  "1004"
  "1005"
)

# -----------------------------
# LEARNING RATE SWEEPS
# -----------------------------
# LLaMA learning rates
llama_lrs=(
  # "5e-6"
  # "1e-5"
  "3e-5"
  # "5e-5"
  # "0.0001"
)

# Mistral learning rates
mistral_lrs=(
  # "1e-6"
  # "3e-6"
  "5e-6"
  # "1e-5"
#   "3e-5"
)

slurm_script="run_cue_faithfulness.sh"

# -----------------------------
# SUBMIT JOBS
# -----------------------------
for model in "${models[@]}"; do

  # Determine LR sweep for this model
  if [[ "$model" == meta-llama/* ]]; then
    lr_list=("${llama_lrs[@]}")
  elif [[ "$model" == mistralai/* ]]; then
    lr_list=("${mistral_lrs[@]}")
  else
    echo "ERROR: unknown model family for model: $model"
    exit 1
  fi

  for dataset in "${datasets[@]}"; do
    for lr in "${lr_list[@]}"; do
      for c in "${cue_types[@]}"; do
        for s in "${seeds[@]}"; do
        
        jobname="cue_faithfulness_$(basename $model)_${dataset}_lr${lr}_numc${nc}"

        echo "Submitting job: $jobname"
        echo "  model: $model"
        echo "  dataset: $dataset"
        echo "  lr: $lr"
        echo "  cue_type: $c"
        echo "  seed: $s"

        sbatch \
          --job-name="${jobname}" \
          --export=MODEL_NAME="${model}",DATASET="${dataset}",LR="${lr}",CUE="${c}",SEED="${s}" \
          "$slurm_script"
        done
      done
    done
  done
done
