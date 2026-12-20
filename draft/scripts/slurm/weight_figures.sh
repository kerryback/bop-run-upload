#!/bin/bash
#SBATCH -J draft_wfig
#SBATCH -A kellogg
#SBATCH -p kellogg
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 1:30:00
#SBATCH -o weight_figures.%j.log
# The three weight figures.  Run after weights.sh.  From draft/scripts/slurm:  sbatch weight_figures.sh
set -euo pipefail
S=${SLURM_SUBMIT_DIR:-$(pwd)}; source "$S/../../../variants/klc/klc_env.sh"
python "$S/../make_weights.py" benchmark 3c 3b
