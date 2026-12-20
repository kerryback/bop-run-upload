"""DKKM weights in the convention of the tables (dkkm_paper.py), at P = 3600 and the economy's z*, averaged over the same 20 feature
draws.  Copies the existing wts_*.parquet with w_dkkm replaced into mlp/data_paper.  Writes nothing unless the mean Sharpe ratio over
draws and months reproduces the recorded one.  usage: python wts_paper.py MODEL TAG SEED Z"""
import sys, os, json, numpy as np, pandas as pd
from paths import REPO, B; sys.path.insert(0, os.path.join(REPO, "variants", "common"))
import dkkm_functions as dkkm
model, tag, seed, z = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); R = f"{B}/results"
WIN = 360; NJ = int(os.environ.get("NJ", 4)); NDRAW = int(os.environ.get("NDRAW", 20)); stem = f"{model}_%s_{tag}_s{seed:03d}"; dkkm.WINDOW = WIN
chars = ["size", "bm", "agr", "roe", "mom"] + (["lev"] if model in ("gs_vy", "gs_bx") else [])
panel = pd.read_parquet(os.path.join(R, stem % "panel" + ".parquet")); mom = np.load(os.path.join(R, stem % "moments" + ".npz"))
RFC = list(json.load(open(os.path.join(R, stem % "oracle" + ".json")))["rf_cols"]); dkkm.RF_COLS = RFC
months_m, MU, SIG, KEEP = mom["months"], mom["mu"], mom["Sigma"], mom["keep"]; midx = {int(m): i for i, m in enumerate(months_m)}
panel = panel.set_index(["month", "firmid"]).sort_index(); start, end = int(months_m.min()), int(months_m.max())
ev = [m for m in range(start + WIN, end + 1) if m in midx]; Nt = panel.groupby("month").size()
rng = np.random.default_rng(seed + 7); gg = np.arange(0.5, 1.1, 0.1); half = 1800
M = {}
for m in ev:
    i = midx[m]; d = panel.loc[m]; n = len(d); assert np.array_equal(KEEP[i, :n], d.index.to_numpy()); M[m] = (d, n, MU[i, :n].astype(float), SIG[i, :n, :n].astype(float))
W_ = {m: 0.0 for m in ev}; sr = []
for k in range(NDRAW):
    W = rng.standard_normal(size=(half, len(chars) + len(RFC))); W = rng.choice(gg, size=(half, 1)) * W
    F = dkkm.factors(panel=panel, W=W, n_jobs=NJ, start=start, end=end, model="bgn", chars=chars)[1]; F = F.div(Nt.reindex(F.index), axis=0)
    for m in ev:
        d, n, mu, S = M[m]; X = dkkm.rff(d[chars], d[RFC], W=W, model="bgn")[1].to_numpy() / n; Fw = F.loc[m - WIN:m - 1].to_numpy(dtype=float)
        w = (X @ dkkm.ridge_regr(Fw, np.ones(len(Fw)), None, np.array([z]))).ravel(); W_[m] = W_[m] + w / NDRAW; sr.append(w @ mu / np.sqrt(w @ S @ w))
    print(f"draw {k} done", flush=True)
rec = pd.read_csv(f"{B}/p6/{model}_paper_{tag}_s{seed:03d}.csv"); rec = rec[(rec.P == 3600) & np.isclose(rec.z, z, rtol=1e-6, atol=0)].sharpe.item()
ens = np.mean([W_[m] @ M[m][2] / np.sqrt(W_[m] @ M[m][3] @ W_[m]) for m in ev]); print(f"[check] rebuilt {np.mean(sr):.8f} recorded {rec:.8f}; Sharpe of the averaged weights {ens:.4f}")
if abs(np.mean(sr) - rec) > 1e-5: raise SystemExit("DOES NOT REPRODUCE THE RECORDED SHARPE; nothing written")
new = pd.concat([pd.DataFrame({"month": m, "firmid": M[m][0].index.to_numpy(), "w_new": W_[m]}) for m in ev])
bf = f"{B}/mlp/data_base/wts_{model}_{tag}_s{seed:03d}.parquet"; old = pd.read_parquet(bf if os.path.exists(bf) else f"{B}/mlp/data/wts_{model}_{tag}_s{seed:03d}.parquet"); df = old.merge(new, on=["month", "firmid"], how="left", validate="1:1"); assert len(df) == len(old) == len(new) and df.w_new.notna().all()
print("correlation with the old DKKM weights, mean over months:", round(df.groupby("month")[["w_dkkm", "w_new"]].corr().iloc[0::2, 1].mean(), 3))
df["w_dkkm"] = df.pop("w_new"); os.makedirs(f"{B}/mlp/data_paper", exist_ok=True); df.to_parquet(f"{B}/mlp/data_paper/wts_{model}_{tag}_s{seed:03d}.parquet"); print("WEIGHTS OK", flush=True)
