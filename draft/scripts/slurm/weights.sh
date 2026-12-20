#!/bin/bash
#SBATCH -J draft_wts
#SBATCH -A kellogg
#SBATCH -p kellogg
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH -t 1:30:00
#SBATCH -o weights.%A.%a.log
# Portfolio weights (true SDF, FFC, FMR, DKKM), one (economy, panel) per array task.  Run after dkkm.sh.  From draft/scripts/slurm:
#   sbatch --array=0-179%45 weights.sh
# Task line: MODEL TAG SEED Z BASE.  Z is the DKKM penalty used in the paper.  BASE=1: wts_base.py rebuilds the true/FFC/FMR
# weights first.  BASE=0: they are taken from $BOP_RUNS/mlp/data, written earlier by extract_weights.py.
set -euo pipefail
S=${SLURM_SUBMIT_DIR:-$(pwd)}; source "$S/../../../variants/klc/klc_env.sh"
mapfile -t L < "$S/${TASKS:-tasks_weights.txt}"
set -- ${L[$SLURM_ARRAY_TASK_ID]}
if [ "$5" = "1" ]; then python -W ignore "$S/../wts_base.py" $1 $2 $3; fi
python -W ignore "$S/../wts_paper.py" $1 $2 $3 $4
