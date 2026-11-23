#!/bin/bash
# One GPU job on a Slurm cluster: runs "python <args>" from the source folder.
#   sbatch -J name -p <gpu partition> --gres=gpu:1 -t 02:00:00 slurm/job.sh scaling.py --p 197 --frac 0.15
# GROK_HOME (default ~/grok) holds src/ (this repo), venv/ (torch + numpy) and logs/.
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=%x-%j.out
GROK_HOME="${GROK_HOME:-$HOME/grok}"
cd "$GROK_HOME/src" || exit 1
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "python $*"
exec "$GROK_HOME/venv/bin/python" -u "$@"
