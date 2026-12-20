"""DKKM scored in the PAPER's convention (Didisheim-Ke-Kelly-Malamud, 'APT or AIPT', eqs. 5-6, fn. 13, 15, 21):
  S_t = [sin(gamma Z_t w_p), cos(gamma Z_t w_p)]  raw (no rank-standardisation of the features), Z_t = rank-standardised
        characteristics plus the protocol's conditioning columns, gamma from {0.5,...,1.0}
  F_{t+1} = S_t' R_{t+1} / N_t
  lambda(z) = (zI + E^[F F'])^{-1} E^[F] over the trailing 360 months, z FIXED across P (not scaled by P), no separate market column
  performance metrics averaged over NDRAW feature draws (not an ensemble of weights)
scored on the true conditional moments exactly as run_estimators.evaluate().  usage: python dkkm_paper.py MODEL TAG SEED"""
import sys, os, json, numpy as np, pandas as pd, scipy.linalg as la
from paths import REPO, B; sys.path.insert(0, os.path.join(REPO, "variants", "common"))
import dkkm_functions as dkkm
model, tag, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
R = f"{B}/results"; OUT = f"{B}/p6"; WIN = 360; NJ = int(os.environ.get("NJ", 4))
NDRAW = int(os.environ.get("NDRAW", 20)); PS = [6, 36, 360, 3600]; ZS = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
stem = f"{model}_%s_{tag}_s{seed:03d}"; dkkm.WINDOW = WIN
chars = ["size", "bm", "agr", "roe", "mom"] + (["lev"] if model in ("gs_vy", "gs_bx") else [])
panel = pd.read_parquet(os.path.join(R, stem % "panel" + ".parquet")); mom = np.load(os.path.join(R, stem % "moments" + ".npz"))
osum = json.load(open(os.path.join(R, stem % "oracle" + ".json")))
_RF_ALL = {"bgn_gam": ["rf_stand", "gam_stand"], "gs_bx": ["rf_stand", "gam_stand"], "kp_vy": ["rf_stand"], "kp_vj": ["rf_stand"], "bgn_q": ["rf_stand", "y_stand"],
           "bgn_vy": ["rf_stand", "y_stand", "y2_stand"], "gs_vy": ["rf_stand", "y_stand", "y2_stand"]}
dkkm.RF_COLS = [c for c in _RF_ALL[model] if c in panel.columns]; assert list(dkkm.RF_COLS) == list(osum["rf_cols"]); RFC = list(dkkm.RF_COLS)
months_m, MU, SIG, KEEP = mom["months"], mom["mu"], mom["Sigma"], mom["keep"]; midx = {int(m): i for i, m in enumerate(months_m)}
panel = panel.set_index(["month", "firmid"]).sort_index(); start, end = int(months_m.min()), int(months_m.max())
eval_months = [m for m in range(start + WIN, end + 1) if m in midx]
Nt = panel.groupby("month").size()
rng = np.random.default_rng(seed + 7); gamma_grid = np.arange(0.5, 1.1, 0.1); half = 1800
def evaluate(w, mu, Sigma):
    mean = w @ mu; sd = np.sqrt(max(w @ Sigma @ w, 1e-300)); M2 = Sigma + np.outer(mu, mu); errs = mu - M2 @ w
    return mean / sd, errs @ la.solve(M2, errs, assume_a="pos")
cache = {}
def moments(month):
    if month not in cache:
        i = midx[month]; data = panel.loc[month]; n = len(data); assert np.array_equal(KEEP[i, :n], data.index.to_numpy())
        mu, Sigma = MU[i, :n].astype(float), SIG[i, :n, :n].astype(float); M2 = Sigma + np.outer(mu, mu)
        cache[month] = (data, n, mu, Sigma, la.cho_factor(M2), M2)
    return cache[month]
rows = []
for d in range(NDRAW):
    W = rng.standard_normal(size=(half, len(chars) + len(RFC))); W = rng.choice(gamma_grid, size=(half, 1)) * W
    F = dkkm.factors(panel=panel, W=W, n_jobs=NJ, start=start, end=end, model="bgn", chars=chars)[1]      # raw sin/cos managed portfolios
    F = F.div(Nt.reindex(F.index), axis=0)
    for month in eval_months:
        data, n, mu, Sigma, cho, M2 = moments(month)
        Sraw = dkkm.rff(data[chars], data[RFC], W=W, model="bgn")[1].to_numpy() / n                       # N x 3600 weights of the factors
        Fw = F.loc[month - WIN:month - 1].to_numpy(dtype=float)
        for P in PS:
            num = P // 2; idx = np.concatenate([np.arange(num), np.arange(half, half + num)])
            lam = dkkm.ridge_regr(Fw[:, idx], np.ones(len(Fw)), None, np.array(ZS))                        # (T z I + F'F)^-1 F'1 = (zI + E^[FF'])^-1 E^[F]
            Wt = Sraw[:, idx] @ lam
            m_ = Wt.T @ mu; sd = np.sqrt(np.maximum(np.einsum("ij,ik,kj->j", Wt, Sigma, Wt), 1e-300)); E = mu[:, None] - M2 @ Wt
            hj = np.einsum("ij,ij->j", E, la.cho_solve(cho, E))
            for j, z in enumerate(ZS): rows.append((d, month, P, z, m_[j] / sd[j], hj[j], m_[j], sd[j] ** 2 + m_[j] ** 2, hj[j] + 2 * m_[j] - sd[j] ** 2 - m_[j] ** 2))
    print(f"draw {d} done", flush=True)
res = pd.DataFrame(rows, columns=["draw", "month", "P", "z", "sharpe", "hjd", "mn", "m2", "h0"])
# hjd: the SDF 1 - R at its estimated scale.  hjd_b: the paper's fn. 23, M = 1 - b R with b = E_OS[R]/E_OS[R^2] (one b per
# model over the evaluation months), so HJD^2 = E[h0] - E[R]^2/E[R^2] with h0 = mu'M2^-1 mu the pricing error of M = 1.
per = res.groupby(["draw", "P", "z"]).agg(sharpe=("sharpe", "mean"), hjd=("hjd", lambda x: np.sqrt(x.mean())), mn=("mn", "mean"), m2=("m2", "mean"), h0=("h0", "mean")).reset_index()
per["hjd_b"] = np.sqrt(np.maximum(per.h0 - per.mn ** 2 / per.m2, 0)); per["b"] = per.mn / per.m2
s = per.groupby(["P", "z"])[["sharpe", "hjd", "hjd_b", "b"]].mean().reset_index(); s["seed"] = seed; s["ndraw"] = NDRAW
s.to_csv(os.path.join(OUT, f"{model}_paper_{tag}_s{seed:03d}.csv"), index=False)
print(s.pivot(index="z", columns="P", values="sharpe").round(3).to_string()); print(s.pivot(index="z", columns="P", values="hjd_b").round(3).to_string())
