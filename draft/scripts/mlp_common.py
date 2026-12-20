"""Shared helpers for the GS21 / KP14 / BGN SDF-weight analyses.

Functions:
  rank_standardize_per_date  cross-sectional rank-std within (panel, month)
  train_mlp                  fit a 5x32 ReLU MLP on (X, y)
  get_or_train_mlp           cached wrapper around train_mlp
  make_pd_panel              one partial-dependence panel for a chosen (vary, fixed) pair
  cross_sectional_corr       mean over (panel, month) of Pearson corr(weight, truth)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HIDDEN = (32,) * 5  # 5 hidden layers of width 32, ReLU


def rank_standardize_per_date(df: pd.DataFrame, char_cols,
                              panel_col="_panel", month_col="month") -> pd.DataFrame:
    """Replace each char with (rank-0.5)/N - 0.5 within (panel, month).
    Result is a uniform grid on [-0.5, +0.5]. NaN stays NaN."""
    g = df.groupby([panel_col, month_col])
    for c in char_cols:
        df[c] = g[c].transform(lambda s: (s.rank() - 0.5) / len(s) - 0.5)
    return df


def drop_constant_cols(df: pd.DataFrame, cols):
    """Drop cols whose cross-sectional std is ~0 after rank-std."""
    return [c for c in cols if df[c].std(skipna=True) > 1e-12]


def winsorize_per_group(df: pd.DataFrame, value_col,
                        group_cols=("_panel", "month"), pct=(0.01, 0.99)):
    """Clip df[value_col] in place to its in-group [pct[0], pct[1]] quantile
    range, grouped by group_cols. Used to neutralize defaulted-firm true-SDF
    weights up to 1e9 in magnitude before they dominate the MLP loss or the
    cross-sectional correlation."""
    g = df.groupby(list(group_cols))[value_col]
    lo = g.transform(lambda x: x.quantile(pct[0]))
    hi = g.transform(lambda x: x.quantile(pct[1]))
    df[value_col] = df[value_col].clip(lo, hi)
    return df


def train_mlp(X, y, hidden=HIDDEN, epochs=30, batch_size=8192, lr=1e-3, seed=0):
    """Train a feedforward MLP on standardized (X, y), return (net, scaler)
    where scaler = (X_mean, X_std, y_mean, y_std) so predictions can be
    inverse-transformed back to the original scale."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xm, Xs = X.mean(axis=0), X.std(axis=0)
    Xs = np.where(Xs > 0, Xs, 1.0)
    ym, ys = float(y.mean()), float(y.std()) or 1.0

    Xt = torch.from_numpy(((X - Xm) / Xs).astype(np.float32))
    yt = torch.from_numpy(((y - ym) / ys).astype(np.float32)).unsqueeze(1)

    layers, prev = [], X.shape[1]
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]; prev = h
    layers.append(nn.Linear(prev, 1))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = X.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            opt.zero_grad()
            loss_fn(net(Xt[idx]), yt[idx]).backward()
            opt.step()
    return net, (Xm, Xs, ym, ys)


def predict_mlp(net, scaler, X, batch=8192):
    """Forward-pass X (raw scale) through net and return raw-scale predictions."""
    Xm, Xs, ym, ys = scaler
    Xt = torch.from_numpy(((X - Xm) / Xs).astype(np.float32))
    net.eval()
    out = np.empty(X.shape[0], dtype=np.float32)
    with torch.no_grad():
        for i in range(0, X.shape[0], batch):
            out[i:i+batch] = net(Xt[i:i+batch]).squeeze(1).numpy()
    return out * ys + ym


def get_or_train_mlp(cache_path: Path, X, y, hidden=HIDDEN):
    """Load cached MLP if cache_path exists, else train and cache."""
    if cache_path.exists():
        d = torch.load(cache_path, weights_only=False)
        layers, prev = [], d["n_in"]
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]; prev = h
        layers.append(nn.Linear(prev, 1))
        net = nn.Sequential(*layers)
        net.load_state_dict(d["state_dict"])
        return net, d["scaler"]
    print(f"  training MLP -> {cache_path.name} ...", flush=True)
    net, scaler = train_mlp(X, y, hidden=hidden)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "scaler": scaler,
                "n_in": X.shape[1]}, cache_path)
    return net, scaler


def make_pd_panel(ax, net, scaler, X, char_cols, vary, fixed,
                  n_x=80, fixed_qs=(0.10, 0.30, 0.50, 0.70, 0.90),
                  range_qs=(0.025, 0.975)):
    """Plot fitted weight vs `vary` at 5 quantile levels of `fixed`, with
    every other char held at its pooled mean. Each curve is trimmed to the
    [2.5, 97.5] percentile range of `vary` conditional on `fixed` lying in
    that curve's quantile band, so the plot never extrapolates into corners
    of (vary, fixed) space that the data does not visit."""
    j_v = char_cols.index(vary)
    j_f = char_cols.index(fixed)
    fixed_vals = np.quantile(X[:, j_f], fixed_qs)
    pcts = [int(round(q * 100)) for q in fixed_qs]
    qs = np.array(fixed_qs)
    band_lo = np.concatenate([[0.0], (qs[:-1] + qs[1:]) / 2])
    band_hi = np.concatenate([(qs[:-1] + qs[1:]) / 2, [1.0]])
    base = X.mean(axis=0).astype(np.float32)
    cmap = plt.get_cmap("viridis")

    for k, (lo, hi, fv, pct) in enumerate(zip(band_lo, band_hi, fixed_vals, pcts)):
        f_lo, f_hi = np.quantile(X[:, j_f], [lo, hi])
        mask = (X[:, j_f] >= f_lo) & (X[:, j_f] <= f_hi)
        if mask.sum() < 100:
            continue
        x_lo, x_hi = np.quantile(X[mask, j_v], range_qs)
        x_grid = np.linspace(x_lo, x_hi, n_x).astype(np.float32)
        rows = np.tile(base, (n_x, 1))
        rows[:, j_v] = x_grid
        rows[:, j_f] = fv
        yhat = predict_mlp(net, scaler, rows)
        ax.plot(x_grid, yhat, color=cmap(k / max(1, len(fixed_vals) - 1)),
                linewidth=1.6, label=f"{fixed}={fv:+.2g} (p{pct})")

    ax.axhline(0, color="0.6", linewidth=0.6, linestyle="--")
    ax.set_xlabel(vary)
    ax.legend(fontsize=8, loc="best")


def cross_sectional_corr(df, weight_col, truth_col,
                         group_cols=("_panel", "month"), min_n=5,
                         winsorize=(0.01, 0.99)):
    """At each (panel, month) -- i.e. each cross-section of one simulated
    panel at one date -- compute Pearson corr(weight, truth) across firms,
    then average across all (panel, month) cells. Panels are independent
    simulated worlds, so cross-sections are kept separate per panel rather
    than pooled.

    If `winsorize=(lo, hi)` (default 1st/99th pct), both columns are clipped
    to their in-cell [lo, hi] quantile range before computing corr. This
    prevents a handful of extreme observations (eg defaulted-firm true SDF
    weights up to 1e9) from dominating the within-cell correlation.
    Pass winsorize=None to disable.

    Returns (mean, std, n_cells)."""
    def _corr(x):
        if len(x) <= min_n:
            return np.nan
        w, t = x[weight_col], x[truth_col]
        if winsorize is not None:
            lo, hi = winsorize
            w_lo, w_hi = w.quantile([lo, hi])
            t_lo, t_hi = t.quantile([lo, hi])
            w = w.clip(w_lo, w_hi)
            t = t.clip(t_lo, t_hi)
        return w.corr(t)
    corrs = df.groupby(list(group_cols)).apply(_corr).dropna()
    return float(corrs.mean()), float(corrs.std()), int(len(corrs))
