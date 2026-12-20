"""Complexity figures with DKKM scored in the paper's convention (dkkm_paper.py): raw sin/cos features, F = S'R/N,
lambda(z) = (zI + E^[FF'])^-1 E^[F] at a fixed z, metrics averaged over 20 feature draws; HJD with the paper's fn. 23
rescaling M = 1 - b R, b = E[R]/E[R^2], applied to DKKM, FM and FF alike.  usage: python make_complexity.py [OUTDIR] [tag=z ...]"""
import sys, glob, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from paths import REPO, B; sys.path.insert(0, os.path.join(REPO, "variants")); import campaign_tables as ct
from paths import IMAGES
A = sys.argv[1:]; OUT = A.pop(0) if A and "=" not in A[0] else IMAGES; FIX = dict(a.split("=") for a in A)
P6 = f"{B}/p6"; RES = f"{B}/results"
SECS = {"benchmark": ["bgnbase", "kpbase", "gsbase"], "3c": ["bvyuq2", "vyuq2", "gvylqup5"], "3b": ["bvychs35", "vyg25s", "gvylfs6i"],
        "crash": ["bvy1j", "vy1j", "gvyz10j"], "price": ["bq25", "kpq", "gq25"], "state": ["bvy1ch", "vy1", "gvylf10"]}
PS = [6, 36, 360, 3600]
def classical(tag, seeds):
    d, _ = ct.estimator_dir(tag); rows = []
    for sd in seeds:
        f = next((g for dd in dict.fromkeys([d, RES]) for g in glob.glob(os.path.join(dd, f"*_estimators_{tag}_s{sd:03d}_w360.csv"))), None)
        if f is None: continue
        x = pd.read_csv(f, usecols=["method", "mn", "stdev", "sharpe", "hjd"]); x = x[x.method.isin(["fm", "ff"])]
        x["m2"] = x.stdev ** 2 + x.mn ** 2; x["h0"] = x.hjd + 2 * x.mn - x.m2
        g = x.groupby("method").agg(sharpe=("sharpe", "mean"), mn=("mn", "mean"), m2=("m2", "mean"), h0=("h0", "mean"), hjd=("hjd", lambda v: np.sqrt(v.mean())))
        g["hjd_b"] = np.sqrt(np.maximum(g.h0 - g.mn ** 2 / g.m2, 0)); rows.append(g.assign(seed=sd).reset_index())
    return pd.concat(rows)
for sec, tags in SECS.items():
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), sharex=True)
    for c, tag in enumerate(tags):
        fam = ct.E[tag][0]
        a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{P6}/*_paper_{tag}_s[0-9][0-9][0-9].csv"))])
        cl = classical(tag, sorted(a.seed.unique())); seeds = sorted(set(a.seed) & set(cl.seed)); a = a[a.seed.isin(seeds)]; cl = cl[cl.seed.isin(seeds)]
        e = a.groupby(["z", "P"])[["sharpe", "hjd", "hjd_b"]].mean().reset_index(); cm = cl.groupby("method")[["sharpe", "hjd", "hjd_b"]].mean()
        top = e[e.P == 3600].set_index("z").sharpe; best = float(FIX.get(tag, top.idxmax()))
        print(f"{sec} {fam} {tag} {len(seeds)} seeds  FM SR {cm.sharpe['fm']:.3f} HJD {cm.hjd_b['fm']:.3f} (unscaled {cm.hjd['fm']:.3f})   FF SR {cm.sharpe['ff']:.3f} HJD {cm.hjd_b['ff']:.3f} (unscaled {cm.hjd['ff']:.3f})")
        for z in sorted(e.z.unique()):
            x = e[np.isclose(e.z, z, rtol=1e-6, atol=0)].sort_values("P")
            print(f"    z={z:<7g}{'*' if np.isclose(z, best, rtol=1e-6, atol=0) else ' '} SR {x.sharpe.round(3).tolist()}  HJD {x.hjd_b.round(3).tolist()}  unscaled {x.hjd.round(3).tolist()}")
        x = e[np.isclose(e.z, best, rtol=1e-6, atol=0)].sort_values("P")
        for r, (col, yl) in enumerate((("sharpe", "Sharpe ratio"), ("hjd_b", "HJ distance"))):
            ax = axes[r, c]
            ax.plot(x.P, x[col], marker="o", ms=5, lw=2.2, color="tab:blue", label="DKKM")
            for m, lbl, colr in (("fm", "FMR", "tab:green"), ("ff", "FFC", "tab:orange")):
                ax.axhline(cm[col][m], color=colr, ls="--", lw=1.4, label=lbl)
            ax.set_xscale("log"); ax.set_xticks(PS); ax.set_xticklabels(["6", "36", "360", "3,600"]); ax.minorticks_off()
            if r == 0: ax.set_title({"GS21": "GS", "KP14": "KP"}.get(fam, fam), fontsize=11)
            if r == 1: ax.set_xlabel("number of factors")
            if c == 0: ax.set_ylabel(yl)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=8, fontsize=9, frameon=False)
    fig.savefig(f"{OUT}/complexity_{sec}.png", dpi=160, bbox_inches="tight"); fig.savefig(f"{OUT}/complexity_{sec}.pdf", bbox_inches="tight"); plt.close(fig)
