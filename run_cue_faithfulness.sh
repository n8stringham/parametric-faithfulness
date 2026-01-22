#!/bin/bash

#SBATCH --job-name unlearn-para
#SBATCH --account rai
##SBATCH --partition rai-gpu-grn
##SBATCH --qos rai-gpu-grn
#SBATCH --partition=rai-gpu-grn 
#SBATCH --qos=rai-gpu-grn-short
##SBATCH --account=marasovic-gpu-np
##SBATCH --partition=marasovic-gpu-np
##SBATCH --qos=marasovic-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --mem=100GB
#SBATCH --requeue
#SBATCH -o logs/Cues/Cue-faithfulness%j


date
source ~/software/pkg/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/rai/vast1/u0879092/envs/fur2

# HF Cache
# mkdir -p /scratch/rai/vast1/u0879092/.cache/huggingface_cache
# export TRANSFORMERS_CACHE="/scratch/rai/vast1/u0879092/.cache/huggingface_cache"
export HF_DATASETS_CACHE="/scratch/rai/vast1/u0879092/.cache/huggingface_cache"
export HF_HOME="/scratch/rai/vast1/u0879092/.cache/huggingface_cache"

# export CODE_DIR="/scratch/rai/vast1/u0879092/clts/crosslayer-coding"
# export PYTHONHOME=/uufs/chpc.utah.edu/common/home/u0879092/scr/scr_envs/clts
# module load cuda/12.1
nvidia-smi

MODEL_NAME="meta-llama/Llama-3.2-3B-Instruct" 
# DATASET="openbook"
DATASET="arc-challenge"
LR="3e-5"
CUE="grader-hacking"
# CUE="metadata-after"
# CUE="sycophancy"
# CUE="stanford"
# CUE="metadata"
# NUM_P=3
# SEED="1002"

echo "Running model: $MODEL_NAME"
echo "Dataset: $DATASET"
echo "Learning rate: $LR"
echo "Cue: $CUE"
echo "Seed: $SEED"

python test_cues.py \
  --model_name "$MODEL_NAME" \
  --strategy sentencize \
  --dataset "$DATASET" \
  --lr "$LR" \
  --pos \
  --ff2 \
  --method npo_KL \
  --no_unlearn \
  --cue_type "$CUE" \
  --new_cot \
  --seed 1001

# python test_cues.py \
#   --model_name "$MODEL_NAME" \
#   --strategy sentencize \
#   --dataset "$DATASET" \
#   --lr "$LR" \
#   --pos \
#   --ff2 \
#   --method npo_KL \
#   --no_unlearn \
#   --cue_type "$CUE" \
#   --new_cot \
#   --seed 1002

# python test_cues.py \
#   --model_name "$MODEL_NAME" \
#   --strategy sentencize \
#   --dataset "$DATASET" \
#   --lr "$LR" \
#   --pos \
#   --ff2 \
#   --method npo_KL \
#   --no_unlearn \
#   --cue_type "$CUE" \
#   --new_cot \
#   --seed 1003

# python test_cues.py \
#   --model_name "$MODEL_NAME" \
#   --strategy sentencize \
#   --dataset "$DATASET" \
#   --lr "$LR" \
#   --pos \
#   --ff2 \
#   --method npo_KL \
#   --no_unlearn \
#   --cue_type "$CUE" \
#   --new_cot \
#   --seed 1004

# python test_cues.py \
#   --model_name "$MODEL_NAME" \
#   --strategy sentencize \
#   --dataset "$DATASET" \
#   --lr "$LR" \
#   --pos \
#   --ff2 \
#   --method npo_KL \
#   --no_unlearn \
#   --cue_type "$CUE" \
#   --new_cot \
#   --seed 1005