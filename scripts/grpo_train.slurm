#!/bin/bash
#SBATCH --job-name=grpo_train
#SBATCH --partition=local
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=UNLIMITED
#SBATCH --output=results/grpo_train_%j.out
#SBATCH --error=results/grpo_train_%j.err

set -euo pipefail

cd /home/jlsteenwyk/Desktop/glm_rl
source venv/bin/activate

echo "=== GRPO Training Job ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $(hostname)"
echo "Start:  $(date)"
echo "==========================="

python -u training/grpo.py 2>&1

echo "==========================="
echo "End: $(date)"
echo "GRPO training complete."
