#!/bin/bash
# Step 6, part 2 at larger p: the quadratic network under SGD with an L2 penalty, p = 127 ... 401.
# Fewer steps at the largest p (each step costs about p^3); weights are saved at 1k, 3k, 10k and 30k
# steps as well, so the frequency count can be followed over training at every p.
#   sbatch -J freqp -p <gpu partition> --gres=gpu:1 -t 04:00:00 slurm/freq_p.sh
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=%x-%j.out
GROK_HOME="${GROK_HOME:-$HOME/grok}"
cd "$GROK_HOME/src" || exit 1
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
for spec in "127 100000" "197 100000" "251 50000" "401 30001"; do
  set -- $spec
  "$GROK_HOME/venv/bin/python" -u freq.py --p $1 --arm quad_sgd_p --steps $2 --out "$GROK_HOME/runs/freq" || exit 1
done
