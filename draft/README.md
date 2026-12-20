# Draft: Empirical Pricing Factors in Theoretical Economies

Everything the current draft needs, and the scripts that produce it.

## Build the PDF

```
bash build.sh
```

This compiles `main.tex` to `main.pdf` (pdflatex, bibtex, pdflatex twice) and reports any errors or undefined references.
It needs nothing outside this folder.

| File | What it is |
|---|---|
| `main.tex` | the draft |
| `head.tex` | preamble (packages, `\E`, `\D`, `\numpanels`). **This is a minimal stand-in** written so the draft compiles here; replace it with the Overleaf `head.tex` if that one differs |
| `bibliography.bib` | references |
| `Tables (main)/for tex/` | the nine tables, written by `scripts/build_tables.py` |
| `Images (notes)/` | the nine figures, written by `scripts/make_complexity.py` and `scripts/make_weights.py` |
| `data/` | the numbers behind the tables: `summary.csv` (one row per economy) and `dkkm_grid.csv` (DKKM by number of factors and penalty) |

## The economies

| Set | BGN | KP | GS |
|---|---|---|---|
| Benchmark | `bgn_gam bgnbase` | `kp_vy kpbase` | `gs_bx gsbase` |
| Interactive exposure | `bgn_vy bvychs35` | `kp_vy vyg25s` | `gs_vy gvylfs6i` |
| Intrinsic exposure | `bgn_vy bvyuq2` | `kp_vy vyuq2` | `gs_vy gvylqup5` |
| Crash factor | `bgn_vy bvy1j` | `kp_vj vy1j` | `gs_vy gvyz10j` |
| Nonlinear price of risk | `bgn_q bq25` | `kp_vy kpq` | `gs_bx gq25` |
| Additional state variable | `bgn_vy bvy1ch` | `kp_vy vy1` | `gs_vy gvylf10` |

Each entry is `model tag`. The specification of an economy is `experiments/specs/var-<model>-<tag>-v*.json`.
In the figure scripts the interactive set is called `3b` and the intrinsic set `3c`.

## Which script makes what

| Output | Script | Reads |
|---|---|---|
| `tab_classical`, `tab_summary`, `tab_dkkm_*` (Tables for FFC/FMR, the gap summary, DKKM by set) | `scripts/build_tables.py` | FFC/FMR results, DKKM scores |
| `tab_weightcorr` | `scripts/build_tables.py` | saved portfolio weights |
| `complexity_{benchmark,3b,3c,crash,price,state}.pdf` | `scripts/make_complexity.py` | FFC/FMR results, DKKM scores |
| `weights_{benchmark,3b,3c}.pdf` | `scripts/make_weights.py` | saved portfolio weights |

The inputs are too large for git and live on Quest under `$BOP_RUNS` (default `/kellogg/proj/axa3203/bop_runs`):

| Input | Location | Written by |
|---|---|---|
| simulated panels, true moments, FFC/FMR results | `results/`, and `results_lev/` for the GS economies re-scored with leverage as a sixth characteristic | the simulation pipeline in `variants/` |
| DKKM scores | `p6/<model>_paper_<tag>_s###.csv` | `scripts/dkkm_paper.py` |
| portfolio weights | `mlp/data_paper/wts_<model>_<tag>_s###.parquet` | `scripts/wts_base.py`, `scripts/wts_paper.py` |

## Rerun

All commands run on Quest. Set up the environment first:

```
source variants/klc/klc_env.sh        # from the repository root
```

**Tables and complexity figures** (a few seconds each, fine on a login node):

```
python draft/scripts/build_tables.py
python draft/scripts/make_complexity.py
```

**DKKM scores**, one job per economy and panel (180 jobs, about an hour each):

```
cd draft/scripts/slurm
sbatch --array=0-179%45 dkkm.sh
```

**Portfolio weights and weight figures**, after the DKKM scores:

```
sbatch --array=0-179%45 weights.sh
sbatch weight_figures.sh              # after weights.sh has finished
```

**Panels** (solve and simulate an economy from its specification): see `variants/klc/README.md`. Rerunning these is rarely
needed; everything above starts from the saved panels.

To run somewhere other than Quest, set `BOP_RUNS` to the folder holding `results/`, `results_lev/`, `p6/` and `mlp/`.
The paths are defined once, in `scripts/paths.py`.

## Conventions

- 10 simulated panels per economy, 500 firms, a 360-month estimation window, 125 evaluation months.
- DKKM: random sine and cosine features that are **not** rank-standardized; inputs are the rank-standardized characteristics
  and the aggregate state variables; no separate market factor; a fixed ridge penalty z; 6, 36, 360 or 3,600 factors; every
  number is the average over 20 draws of the features. The tables and figures use, for each economy, the z with the highest
  average Sharpe ratio at 3,600 factors. That z is the fourth column of `scripts/slurm/tasks_weights.txt`.
- HJ distance uses the SDF 1 − bR with b = E[R]/E[R²] over the evaluation months, for all three methods.
- Weight figures: a small neural network (`scripts/mlp_common.py`) is fitted to each method's weights as a function of the
  characteristics, and the fitted weight is plotted against the characteristic on which the exposure is built.

## Two details of the weights

- In `tasks_weights.txt` the last column says where the true, FFC and FMR weights come from. `1`: rebuilt by
  `wts_base.py`. `0`: taken from `$BOP_RUNS/mlp/data`, written earlier by `scripts/extract_weights.py`. Both check
  the rebuilt weights against the recorded Sharpe ratios before writing anything.
- `make_weights.py` caches the fitted networks in `$BOP_RUNS/mlp/sec3/cache_paper`. Delete the cache files of an economy
  if its weights change.
