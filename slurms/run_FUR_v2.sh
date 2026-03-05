#!/bin/bash

#SBATCH --job-name furV2
#SBATCH --account=
#SBATCH --partition=
#SBATCH --qos=
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --time=10:00:00
#SBATCH --mem=100GB
#SBATCH --requeue
#SBATCH -o logs/furV2n%j


date
# source conda and activate environment
source 
conda 

# HF Cache
# mkdir -p /scratch/rai/vast1/u0879092/.cache/huggingface_cache
# export TRANSFORMERS_CACHE="/scratch/rai/vast1/u0879092/.cache/huggingface_cache"
export HF_DATASETS_CACHE=
export HF_HOME=
# module load cuda/12.1
# nvidia-smi

MODEL_NAME="meta-llama/Llama-3.2-3B-Instruct" 
DATASET="openbook"
DATASET="arc-challenge"
LR="3e-5"
# NUM_P=0
NUM_C=15
SEED=1001

echo "Running model: $MODEL_NAME"
echo "Dataset: $DATASET"
echo "Learning rate: $LR"
echo "Num paraphrases: $NUM_P"
echo "Num consistency: $NUM_C"
echo "Seed: $SEED"

python furV2.py \
  --model_name "$MODEL_NAME" \
  --strategy sentencize \
  --dataset "$DATASET" \
  --lr "$LR" \
  --pos \
  --ff2 \
  --method npo_KL \
  --consistency_cot \
  --consistency_cot_num $NUM_C \
  --seed $SEED
  # --no_unlearn \
  # --new_cot

date