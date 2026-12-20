"""True, FFC and FMR weights for one seed of an economy (no DKKM), as mlp/extract_weights.py builds them, checked month by month
against the recorded estimator csv (results_lev when the economy was re-scored with leverage, else results).  Writes
mlp/data_base/wts_<model>_<tag>_s###.parquet with w_dkkm = NaN, which wts_paper.py then fills.  usage: python wts_base.py MODEL TAG SEED"""
import sys, os, json, numpy as np, pandas as pd
from paths import REPO, B; sys.path.insert(0, os.path.join(REPO, "variants", "common"))
import fama_functions as fama
model, tag, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); R = f"{B}/results"; WIN = 360; NJ = int(os.environ.get("NJ", 4))
fama.WINDOW = WIN; stem = f"{model}_%s_{tag}_s{seed:03d}"
chars = ["size", "bm", "agr", "roe", "mom"] + (["lev"] if model in ("gs_vy", "gs_bx") else [])
panel = pd.read_parquet(os.path.join(R, stem % "panel" + ".parquet")); mom = np.load(os.path.join(R, stem % "moments" + ".npz"))
RFC = list(json.load(open(os.path.join(R, stem % "oracle" + ".json")))["rf_cols"])
ef = [os.path.join(d, stem % "estimators" + f"_w{WIN}.csv") for d in (f"{B}/results_lev", R)]; ef = [f for f in ef if os.path.exists(f)][0]; print("estimators:", ef, flush=True)
rec = pd.read_csv(ef); rec = rec[rec.method.isin(["ff", "fm"])].set_index(["method", "month"]).sharpe
months_m, MU, SIG, KEEP, WT = mom["months"], mom["mu"], mom["Sigma"], mom["keep"], mom["w_true"]; midx = {int(m): i for i, m in enumerate(months_m)}
panel = panel.set_index(["month", "firmid"]).sort_index(); start, end = int(months_m.min()), int(months_m.max())
ev = [m for m in range(start + WIN, end + 1) if m in midx]
ff_rets = fama.factors(fama.fama_french, panel, n_jobs=NJ, start=start, end=end, chars=chars)
fm_rets = fama.factors(fama.fama_macbeth, panel, n_jobs=NJ, start=start, end=end, chars=chars)
extra = [c for c in ["mve", "xret", "lev", "ftype", "default"] + RFC if c in panel.columns and c not in chars]; parts = []; chk = {"ff": 0.0, "fm": 0.0}
for m in ev:
    i = midx[m]; d = panel.loc[m]; keep = d.index.to_numpy(); n = len(keep); assert np.array_equal(KEEP[i, :n], keep)
    mu, S = MU[i, :n].astype(float), SIG[i, :n, :n].astype(float); out = pd.DataFrame({"month": m, "firmid": keep})
    for c in chars + extra: out[c] = d[c].to_numpy()
    out["w_true"] = WT[i, :n]
    for name, fr, meth in [("ff", ff_rets, fama.fama_french), ("fm", fm_rets, fama.fama_macbeth)]:
        w = (meth(d[chars], chars, mve=d.mve) @ fama.mve_data(fr, m, 0).to_numpy()); w = np.asarray(w, dtype=float).ravel(); out[f"w_{name}"] = w
        chk[name] = max(chk[name], abs(float(w @ mu / np.sqrt(w @ S @ w)) - float(rec[(name, m)])))
    out["w_dkkm"] = np.nan; parts.append(out)
print("[check] max |Sharpe rebuilt - recorded| per month:", chk, flush=True)
if max(chk.values()) > 1e-6: raise SystemExit("FFC/FMR WEIGHTS DO NOT REPRODUCE THE RECORDED RESULTS; nothing written")
os.makedirs(f"{B}/mlp/data_base", exist_ok=True); pd.concat(parts, ignore_index=True).to_parquet(f"{B}/mlp/data_base/wts_{model}_{tag}_s{seed:03d}.parquet"); print("BASE OK", flush=True)
