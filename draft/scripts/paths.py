"""Locations used by every script in this folder.  Override with the environment variables BOP_REPO and BOP_RUNS.
BOP_RUNS holds the simulated panels and estimator output (results/, results_lev/), the DKKM scores (p6/) and the saved
portfolio weights (mlp/).  On Quest it is /kellogg/proj/axa3203/bop_runs."""
import os
DRAFT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get("BOP_REPO", os.path.dirname(DRAFT))
B = os.environ.get("BOP_RUNS", "/kellogg/proj/axa3203/bop_runs")
TABLES = os.path.join(DRAFT, "Tables (main)", "for tex"); IMAGES = os.path.join(DRAFT, "Images (notes)"); DATA = os.path.join(DRAFT, "data")
