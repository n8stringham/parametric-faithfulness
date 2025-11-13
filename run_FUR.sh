#!/bin/bash

#SBATCH --job-name unlearn-para
#SBATCH --account rai
##SBATCH --partition rai-gpu-grn
##SBATCH --qos rai-gpu-grn
#SBATCH --partition=rai-gpu-grn 
#SBATCH --qos=rai-gpu-grn-short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --mem=100GB
#SBATCH --requeue
#SBATCH -o logs/FUR_para%j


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
# nvidia-smi
# sample script 
python test_paraphrases.py --model_name meta-llama/Llama-3.2-3B-Instruct --strategy sentencize --stepwise --dataset openbook --lr 3e-05 --pos --ff2 --method npo_KL --paraphrase
# meta-llama/Llama-3.2-3B-Instruct 
# 'microsoft/Phi-3-mini-4k-instruct'
date