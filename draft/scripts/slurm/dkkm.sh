#!/bin/bash
#SBATCH -J draft_dkkm
#SBATCH -A kellogg
#SBATCH -p kellogg
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH -t 3:00:00
#SBATCH -o dkkm.%A.%a.log
# DKKM in the paper's convention, one (economy, panel) per array task.  From draft/scripts/slurm:
#   sbatch --array=0-179%45 dkkm.sh            (TASKS=<file> for another task list)
set -euo pipefail
S=${SLURM_SUBMIT_DIR:-$(pwd)}; source "$S/../../../variants/klc/klc_env.sh"
mapfile -t L < "$S/${TASKS:-tasks_dkkm.txt}"
python -W ignore "$S/../dkkm_paper.py" ${L[$SLURM_ARRAY_TASK_ID]}
