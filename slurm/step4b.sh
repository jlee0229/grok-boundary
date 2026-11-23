#!/bin/bash
# Step-4 follow-up on a Slurm GPU (any type): fresh pair-removal batches with early weights ("full"), then
# removals at later steps including step 0 ("late --zero"). About an hour on one L40S.
#   sbatch -J step4b -p <gpu partition> --gres=gpu:1 -t 03:00:00 slurm/step4b.sh
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=%x-%j.out
GROK_HOME="${GROK_HOME:-$HOME/grok}"
cd "$GROK_HOME/src" || exit 1
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
for b in 0 1 2 3; do
  for part in "full" "late --zero"; do
    "$GROK_HOME/venv/bin/python" -u step4b.py --frac 0.3 --part $part --block $b --out "$GROK_HOME/runs/step4b" || exit 1
  done
done
