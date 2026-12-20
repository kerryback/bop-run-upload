"""Tables for the draft, from saved results.  usage: python build_tables.py [OUTDIR]   (default: the draft's table folder, csv summaries in data/)
DKKM: bop_runs/p6/*_paper_* (same scoring as the complexity figures: raw sin/cos features, fixed ridge penalty z, no separate
market column, mean over 20 feature draws).  FFC/FMR: the monthly estimator files.  HJ distance: SDF 1 - b R with b = E[R]/E[R^2]
over the evaluation months, as in the figures.
Weight correlations: bop_runs/mlp/data_paper (wts_paper.py).  Every number: mean over 10 simulated panels of the 125-month average."""
import os, re, sys, glob
from paths import B, TABLES, DATA
import numpy as np, pandas as pd
RES, LEV, P6 = f"{B}/results", f"{B}/results_lev", f"{B}/p6"
OUT = sys.argv[1] if len(sys.argv) > 1 else TABLES; CSV = sys.argv[1] if len(sys.argv) > 1 else DATA
SETS = [("benchmark", "Benchmark", ["bgnbase", "kpbase", "gsbase"]),
        ("interactive", "Interactive exposure", ["bvychs35", "vyg25s", "gvylfs6i"]),
        ("intrinsic", "Intrinsic exposure", ["bvyuq2", "vyuq2", "gvylqup5"]),
        ("crash", "Crash factor", ["bvy1j", "vy1j", "gvyz10j"]),
        ("price", "Nonlinear price of risk", ["bq25", "kpq", "gq25"]),
        ("state", "Additional state variable", ["bvy1ch", "vy1", "gvylf10"])]
MODELS = ["BGN", "KP", "GS"]; PS = [6, 36, 360, 3600]; NS = 10
def one(dirs, pat):
    for d in dirs:
        g = glob.glob(os.path.join(d, pat))
        if g: assert len(g) == 1, g; return g[0]
def classical(tag):
    rows = []
    for s in range(NS):
        x = pd.read_csv(one([LEV, RES], f"*_estimators_{tag}_s{s:03d}_w360.csv"), usecols=["method", "mn", "stdev", "sharpe", "hjd"])
        x = x[x.method.isin(["fm", "ff"])]; assert not x.isna().any().any(), (tag, s)
        x["m2"] = x.stdev ** 2 + x.mn ** 2; x["h0"] = x.hjd + 2 * x.mn - x.m2
        g = x.groupby("method")[["sharpe", "mn", "m2", "h0"]].mean(); g["hjd"] = np.sqrt(np.maximum(g.h0 - g.mn ** 2 / g.m2, 0))
        rows.append(g[["sharpe", "hjd"]].assign(seed=s).reset_index())
    return pd.concat(rows)
def dkkm(tag):
    fs = sorted(glob.glob(f"{P6}/*_paper_{tag}_s[0-9][0-9][0-9].csv"))
    if len(fs) < NS: return None
    a = pd.concat([pd.read_csv(f) for f in fs]); assert (a.ndraw == 20).all() and a.seed.nunique() == NS
    return a.drop(columns="hjd").rename(columns={"hjd_b": "hjd"})[["seed", "P", "z", "sharpe", "hjd"]]
def wcorr(tag):
    """Rank correlation of each method's weights with the true SDF weights: mean over months, by panel (weights: p6/wts_paper.py)."""
    fs = sorted(glob.glob(f"{B}/mlp/data_paper/wts_*_{tag}_s[0-9][0-9][0-9].parquet"))
    if len(fs) < NS: return None
    o = []
    for f in fs:
        d = pd.read_parquet(f, columns=["month", "w_true", "w_fm", "w_ff", "w_dkkm"])
        o.append(d.groupby("month")[["w_true", "w_fm", "w_ff", "w_dkkm"]].corr(method="spearman").xs("w_true", level=1)[["w_fm", "w_ff", "w_dkkm"]].mean())
    return pd.DataFrame(o)
def tstat(v): v = np.asarray(v); return v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
def f3(v, sign=False): return f"${v:+.3f}$" if sign else f"{v:.3f}"
def write(name, s): open(os.path.join(OUT, name + ".tex"), "w").write(s)
def table(cap, lab, note, body, size="\\small"):
    sep = " " if cap.endswith("?") else (": " if ":" not in cap else ". ")   # caption below the table, title and notes together
    return ("\\begin{table}[p]\n\\centering\n\\singlespacing" + size + "\n" + body +
            "\n\\caption{" + cap + sep + note + "}\n\\label{" + lab + "}\n\\end{table}\n")
UNITS = "Each value is the average over 10 simulated panels of the mean over 125 out-of-sample months, estimated on rolling 360-month windows. Sharpe ratios are true conditional monthly Sharpe ratios."
C, D = {}, {}
for _, _, tags in SETS:
    for t in tags: C[t] = classical(t); D[t] = dkkm(t)
long = []
# ---- Table 1: FFC and FMR
b = ["\\begin{tabular}{l*{6}{c}}", "\\toprule", " & \\multicolumn{2}{c}{BGN} & \\multicolumn{2}{c}{KP} & \\multicolumn{2}{c}{GS} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}", " & FFC & FMR & FFC & FMR & FFC & FMR \\\\", "\\midrule"]
for col, ttl in (("sharpe", "(a) Sharpe ratio"), ("hjd", "(b) HJ distance")):
    b.append("\\multicolumn{7}{l}{\\emph{Panel " + ttl + "}} \\\\")
    for _, nm, tags in SETS:
        cells = []
        for t in tags:
            m = C[t].groupby("method")[col].mean(); cells += [f3(m["ff"]), f3(m["fm"])]
        b.append(nm + " & " + " & ".join(cells) + " \\\\")
    b.append("\\addlinespace" if col == "sharpe" else "\\bottomrule")
write("tab_classical", table("Performance of the FFC and FMR models", "tab:fama",
      UNITS + " The HJ distance is between the estimated and the true tradable SDF.", "\n".join(b + ["\\end{tabular}"])))
# ---- DKKM minus FMR, by penalty and number of factors, one table per set of economies
summ = []
for key, nm, tags in SETS:
    if any(D[t] is None for t in tags): print("SKIP (DKKM not finished):", key); continue
    zs = sorted(D[tags[0]].z.unique()); e = {t: D[t].groupby(["z", "P"])[["sharpe", "hjd"]].mean() for t in tags}; cm = {t: C[t].groupby("method")[["sharpe", "hjd"]].mean() for t in tags}
    b = ["\\begin{tabular}{l*{12}{r}}", "\\toprule", " & " + " & ".join("\\multicolumn{4}{c}{" + m + "}" for m in MODELS) + " \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}", "$z$ & " + " & ".join(["6", "36", "360", "3,600"] * 3) + " \\\\", "\\midrule"]
    for col, ttl in (("sharpe", "(a) Sharpe ratio, DKKM minus FMR"), ("hjd", "(b) HJ distance, DKKM minus FMR")):
        b.append("\\multicolumn{13}{l}{\\emph{Panel " + ttl + "}} \\\\")
        for z in zs:
            if z > 1.01: continue                                            # z = 10 repeats z = 1
            cells = []
            for t in tags:
                g = e[t][col].unstack("P") - cm[t].loc["fm", col]; best = g.stack().max() if col == "sharpe" else g.stack().min()
                for P in PS:
                    v = g.loc[z, P]; s = f"{v:+.3f}".replace("+0.", "+.").replace("-0.", "-.")
                    cells.append("$\\mathbf{" + s + "}$" if v == best else f"${s}$")
                    long.append(dict(set=key, model=MODELS[tags.index(t)], tag=t, metric=col, z=z, P=P, dkkm=e[t][col][(z, P)], fmr=cm[t].loc["fm", col], ffc=cm[t].loc["ff", col]))
            b.append(f"$10^{{{int(round(np.log10(z)))}}}$ & " + " & ".join(cells) + " \\\\")
        b.append("\\midrule" if col == "sharpe" else "\\bottomrule")
    write("tab_dkkm_" + key, table("DKKM relative to FMR: " + nm[0].lower() + nm[1:], "tab:dkkm_" + key,
          "Columns vary by the number of DKKM factors and rows vary by the ridge penalty $z$. Positive numbers in panel (a) and negative numbers in panel (b) mean that DKKM outperforms FMR. The best DKKM specification for each model and panel is marked in bold. " + UNITS.replace("Each value", "Each number"),
          "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(b + ["\\end{tabular}"]) + "}", ""))
    for t, m in zip(tags, MODELS):
        top = e[t].xs(3600, level="P"); z = top.sharpe.idxmax(); d = D[t][(D[t].P == 3600) & (D[t].z == z)].set_index("seed")
        r = dict(set=key, name=nm, model=m, tag=t, z=z)
        for col in ("sharpe", "hjd"):
            c = C[t].pivot(index="seed", columns="method", values=col); bm = c.mean().idxmax() if col == "sharpe" else c.mean().idxmin()
            g = (d[col] - c[bm]) * (1 if col == "sharpe" else -1)
            r.update({f"{col}_best": c[bm].mean(), f"{col}_which": {"fm": "FMR", "ff": "FFC"}[bm], f"{col}_dkkm": d[col].mean(), f"{col}_gap": g.mean(), f"{col}_t": tstat(g), f"{col}_pos": int((g > 0).sum())})
        wc = wcorr(t)
        if wc is not None:
            bc = wc[["w_fm", "w_ff"]].mean().idxmax(); g = wc.w_dkkm - wc[bc]
            r.update(corr_fm=wc.w_fm.mean(), corr_ff=wc.w_ff.mean(), corr_best=wc[bc].mean(), corr_dkkm=wc.w_dkkm.mean(), corr_gap=g.mean(), corr_t=tstat(g), corr_pos=int((g > 0).sum()))
        summ.append(r)
S = pd.DataFrame(summ); S.to_csv(f"{CSV}/summary.csv", index=False); pd.DataFrame(long).to_csv(f"{CSV}/dkkm_grid.csv", index=False)
# ---- summary of the gaps
b = ["\\begin{tabular}{llcccrc@{\\hskip 14pt}cccr}", "\\toprule", " & & \\multicolumn{5}{c}{Sharpe ratio} & \\multicolumn{4}{c}{HJ distance} \\\\", "\\cmidrule(lr){3-7}\\cmidrule(lr){8-11}",
     " & & best of & & & & panels & best of & & reduc- & \\\\", " & & FFC, FMR & DKKM & gap & $t$ & $>0$ & FFC, FMR & DKKM & tion & $t$ \\\\", "\\midrule"]
for i, (key, nm, _) in enumerate(SETS):
    q = S[S.set == key]
    if q.empty: continue
    if i: b.append("\\addlinespace")
    for j, r in enumerate(q.itertuples()):
        b.append(f"{nm if j == 0 else ''} & {r.model} & {r.sharpe_best:.3f} & {r.sharpe_dkkm:.3f} & {f3(r.sharpe_gap, True)} & ${r.sharpe_t:.1f}$ & {r.sharpe_pos}/10 & {r.hjd_best:.3f} & {r.hjd_dkkm:.3f} & {f3(r.hjd_gap, True)} & ${r.hjd_t:.1f}$ \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_summary", table("Which features of the models generate a gap?", "tab:summary",
      "DKKM uses 3,600 factors and, for each economy, the penalty $z$ with the highest average Sharpe ratio (the one plotted in the figures). The best of FFC and FMR is the one with the better average. The gap is DKKM minus that model, and the reduction is that model's HJ distance minus DKKM's, so positive numbers indicate outperformance of DKKM in both cases. The $t$-statistics are for the mean across the 10 panels. " + UNITS, "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(b) + "}", ""))
# ---- weight correlations, written only when every economy has saved weights
if "corr_dkkm" in S and S.corr_dkkm.notna().all():
    b = ["\\begin{tabular}{llcccrrc}", "\\toprule", " & & FFC & FMR & DKKM & gap & $t$ & panels $>0$ \\\\", "\\midrule"]
    for i, (key, nm, _) in enumerate(SETS):
        if i: b.append("\\addlinespace")
        for j, r in enumerate(S[S.set == key].itertuples()):
            b.append(f"{nm if j == 0 else ''} & {r.model} & ${r.corr_ff:.2f}$ & ${r.corr_fm:.2f}$ & ${r.corr_dkkm:.2f}$ & ${r.corr_gap:+.2f}$ & ${r.corr_t:.1f}$ & {r.corr_pos}/10 \\\\")
    write("tab_weightcorr", table("Correlation of estimated and true portfolio weights", "tab:weightcorr",
          "Each value is the cross-sectional rank correlation between a method's portfolio weights and the weights of the true SDF portfolio, averaged over 125 out-of-sample months and 10 simulated panels. DKKM uses 3,600 factors and the penalty $z$ of Table~\\ref{tab:summary}, and its weights are averaged over the 20 draws of the random features. The gap is the correlation of DKKM minus that of the better of FFC and FMR, and the $t$-statistic is for its mean across the 10 panels.", "\n".join(b + ["\\bottomrule", "\\end{tabular}"])))
else: print("weight-correlation table not written: weights missing for", [r["tag"] for r in summ if "corr_dkkm" not in r])
pd.set_option("display.width", 220); print(S.drop(columns=["name"]).round(3).to_string())
