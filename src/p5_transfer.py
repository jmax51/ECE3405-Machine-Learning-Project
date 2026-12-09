"""Problem 5 - Transfer learning: data-rich SOURCE city -> data-poor TARGET city (Output Power regression).

SOURCE = Davis 6y (train split, ~19k rows). TARGETS = Amherst 3y (main), Huron / Santa Barbara / La Jolla 3y.
Target protocol: chronological 80/20 split of the target sheet. Test = target test split (never used for fitting).
Few-shot labels: k rows drawn at random (seeded) from the target TRAIN split, k in {10, 50, 100, 500};
"all" (= the whole target train split) is reported as an upper-reference.
Per-city normalization (as in Problem 2): inputs standardized with each city's own train statistics
(unsupervised, no labels), target = P / P_cap with P_cap = that city's train-split max power (capacity proxy).
Static features (FEATS_FULL). Seeds 0/1/2 (seed controls the k-sample draw and all model randomness).

Methods
  Zero-shot          : source LightGBM / source MLP applied directly to the target.
  Few-shot           : Ridge / LightGBM / MLP trained ONLY on the k target labels (best of the three per k = baseline).
  Transfer:
   Linear recalibration   : P_t = a * f_src(x) + b, (a, b) fit on the k labels.
   Residual stacking      : Ridge on [f_src(x), x] fit on the k labels (source prediction as a feature).
   Fine-tune MLP (head)   : source MLP, only the last layer retrained on the k labels.
   Fine-tune MLP (all)    : source MLP, all layers fine-tuned (lr 3e-4, early stopping on a 20 % split of k).
   LightGBM warm-start    : continue boosting the source model on the k labels (init_model, 100 small trees).
   Pooled + upweighted    : LightGBM on source + target rows, target rows weighted so they carry 30 % of the weight.
   CORAL + pooled         : CORAL aligns source feature covariance to the (unlabeled) target train inputs, then pooled.
Run:  python src/p5_transfer.py   (~15 min on 2 CPU cores; --plot-only redraws the figure)
"""
from __future__ import annotations

import copy
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMRegressor
from scipy import linalg
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATS_FULL, FIGS, RESULTS, SEEDS, TARGET, agg, chrono_split, load_all, reg_metrics,
                    set_seed, torch_mlp)

warnings.filterwarnings("ignore")
SOURCE = "Davis_6y"
TARGETS = ["Amherst_3y", "Huron_3y", "SantaBarbara_3y", "LaJolla_3y"]
KS = [10, 50, 100, 500, "all"]
FEWSHOT = ["Few-shot Ridge", "Few-shot LightGBM", "Few-shot MLP"]
ZEROSHOT = ["Zero-shot LightGBM", "Zero-shot MLP"]


def lgbm(seed, n=800, lr=0.03, **kw):
    return LGBMRegressor(n_estimators=n, learning_rate=lr, num_leaves=31, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, min_child_samples=kw.pop("mcs", 20), random_state=seed,
                         verbose=-1, n_jobs=2, **kw)


def train_net(net, X, y, seed, epochs=200, lr=1e-3, bs=256, params=None, val_frac=0.15, patience=15, shuffle_val=True):
    set_seed(seed)
    torch.set_num_threads(2)
    n = len(X)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n) if shuffle_val else np.arange(n)
    nv = max(int(n * val_frac), 2) if n >= 10 else 0
    v, t = idx[:nv], idx[nv:]
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    Xt, yt = T(X[t]), T(y[t]).view(-1, 1)
    Xv, yv = (T(X[v]), T(y[v]).view(-1, 1)) if nv else (Xt, yt)
    opt = torch.optim.AdamW(params if params is not None else net.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best, state, bad = np.inf, copy.deepcopy(net.state_dict()), 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            nn.functional.mse_loss(net(Xt[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(net(Xv), yv).item()
        if vl < best - 1e-7:
            best, bad, state = vl, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net


def pnet(net, X):
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32)).view(-1).numpy()


def coral(Xs, Xt, eps=1.0):
    """CORAL: whiten source covariance, re-color with target covariance (Sun et al., 2016)."""
    cs = np.cov(Xs, rowvar=False) + eps * np.eye(Xs.shape[1])
    ct = np.cov(Xt, rowvar=False) + eps * np.eye(Xs.shape[1])
    return Xs @ np.real(linalg.fractional_matrix_power(cs, -0.5)) @ np.real(linalg.fractional_matrix_power(ct, 0.5))


def main():
    data = load_all()
    src = data[SOURCE]
    s_tr, _ = chrono_split(len(src))
    cap_s = src.loc[s_tr, TARGET].max()
    Xs = StandardScaler().fit_transform(src.loc[s_tr, FEATS_FULL].values)
    ys = src.loc[s_tr, TARGET].values / cap_s

    # source models (one per seed)
    src_models = {}
    for seed in SEEDS:
        t0 = time.time()
        gb = lgbm(seed, n=1500, lr=0.02).fit(Xs, ys)
        mlp = train_net(torch_mlp(Xs.shape[1], 1, hidden=(256, 128, 64)), Xs, ys, seed, epochs=150, shuffle_val=False)
        src_models[seed] = (gb, mlp)
        print(f"source models seed {seed}: {time.time() - t0:.0f}s", flush=True)

    rows = []
    for tgt in TARGETS:
        d = data[tgt]
        ttr, tte = chrono_split(len(d))
        cap_t = d.loc[ttr, TARGET].max()
        sc_t = StandardScaler().fit(d.loc[ttr, FEATS_FULL].values)
        Xt_all, Xte = sc_t.transform(d.loc[ttr, FEATS_FULL].values), sc_t.transform(d.loc[tte, FEATS_FULL].values)
        yt_all, yte = d.loc[ttr, TARGET].values / cap_t, d.loc[tte, TARGET].values
        Xs_coral = coral(Xs, Xt_all)  # uses target INPUTS only (unlabeled)
        for seed in SEEDS:
            gb, mlp = src_models[seed]
            zs = {"Zero-shot LightGBM": gb.predict(Xte), "Zero-shot MLP": pnet(mlp, Xte)}
            for k in KS:
                t0 = time.time()
                rng = np.random.default_rng(10_000 * seed + (len(Xt_all) if k == "all" else k))
                idx = np.arange(len(Xt_all)) if k == "all" else np.sort(rng.choice(len(Xt_all), k, replace=False))
                XL, yL = Xt_all[idx], yt_all[idx]
                n = len(idx)
                res = dict(zs)
                # ---- few-shot baselines (target labels only)
                res["Few-shot Ridge"] = Ridge(alpha=1.0).fit(XL, yL).predict(Xte)
                res["Few-shot LightGBM"] = lgbm(seed, n=400, lr=0.05, mcs=max(2, min(20, n // 10))).fit(XL, yL).predict(Xte)
                res["Few-shot MLP"] = pnet(train_net(torch_mlp(XL.shape[1], 1, hidden=(64, 32)), XL, yL, seed,
                                                     bs=min(64, n)), Xte)
                # ---- transfer
                fL_gb, fte_gb = gb.predict(XL), gb.predict(Xte)
                lr_ = LinearRegression().fit(fL_gb[:, None], yL)
                res["Linear recalibration"] = lr_.predict(fte_gb[:, None])
                res["Residual stacking"] = Ridge(alpha=1.0).fit(np.c_[fL_gb, XL], yL).predict(np.c_[fte_gb, Xte])
                head = copy.deepcopy(mlp)
                res["Fine-tune MLP (head)"] = pnet(train_net(head, XL, yL, seed, lr=1e-3, bs=min(64, n),
                                                             params=list(head[-1].parameters())), Xte)
                full = copy.deepcopy(mlp)
                res["Fine-tune MLP (all)"] = pnet(train_net(full, XL, yL, seed, lr=3e-4, bs=min(64, n)), Xte)
                ws = lgbm(seed, n=100, lr=0.02, mcs=max(2, min(20, n // 10)))
                res["LightGBM warm-start"] = ws.fit(XL, yL, init_model=gb.booster_).predict(Xte)
                w_t = 0.3 * len(Xs) / (0.7 * n)  # target rows carry 30 % of total weight
                Xp, yp = np.vstack([Xs, XL]), np.r_[ys, yL]
                wp = np.r_[np.ones(len(Xs)), np.full(n, w_t)]
                res["Pooled + upweighted"] = lgbm(seed, n=600, lr=0.05).fit(Xp, yp, sample_weight=wp).predict(Xte)
                res["CORAL + pooled"] = lgbm(seed, n=600, lr=0.05).fit(np.vstack([Xs_coral, XL]), yp,
                                                                       sample_weight=wp).predict(Xte)
                for name, yhat in res.items():
                    kind = "zero-shot" if name in ZEROSHOT else "few-shot" if name in FEWSHOT else "transfer"
                    rows.append({"target": tgt, "k": str(k), "n_labels": n, "method": name, "kind": kind,
                                 "seed": seed, **reg_metrics(yte, np.clip(yhat, 0, None) * cap_t, cap_t)})
                print(f"{tgt} seed {seed} k={k} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "p5_per_seed.csv", index=False)

    per = pd.DataFrame(rows)
    s = agg(rows, ["target", "k", "n_labels", "method", "kind"])
    s.to_csv(RESULTS / "p5_summary.csv", index=False)

    # ---- headline table: zero-shot best, few-shot best, transfer best per (target, k); gains
    tab = []
    for (tgt, k), g in s.groupby(["target", "k"], sort=False):
        best = {kind: g[g.kind == kind].sort_values("RMSE_mean").iloc[0] for kind in ["zero-shot", "few-shot", "transfer"]}
        tab.append({"target": tgt, "k": k,
                    "zero_shot": f"{best['zero-shot'].method}: {best['zero-shot'].RMSE_mean:.2f}",
                    "few_shot": f"{best['few-shot'].method}: {best['few-shot'].RMSE_mean:.2f}",
                    "transfer": f"{best['transfer'].method}: {best['transfer'].RMSE_mean:.2f} ± {best['transfer'].RMSE_std:.2f}",
                    "gain_vs_fewshot_kW": best["few-shot"].RMSE_mean - best["transfer"].RMSE_mean,
                    "gain_vs_zeroshot_kW": best["zero-shot"].RMSE_mean - best["transfer"].RMSE_mean,
                    "nRMSE_transfer": best["transfer"].nRMSE_mean})
    pd.DataFrame(tab).to_csv(RESULTS / "p5_table.csv", index=False)

    plot(s)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(pd.DataFrame(tab).round(3))


def plot(s):
    """RMSE vs k per target. Line style = kind (dotted zero-shot, dashed few-shot, solid transfer)."""
    methods = list(dict.fromkeys(s.method))
    cmap = plt.get_cmap("tab20")
    colors = {m: cmap(i) for i, m in enumerate(methods)}
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(5 * len(TARGETS), 4.8))
    kpos = {k: i for i, k in enumerate(map(str, KS))}
    for ax, tgt in zip(axes, TARGETS):
        q = s[s.target == tgt]
        for m in methods:
            g = q[q.method == m].assign(x=lambda d: d.k.astype(str).map(kpos)).sort_values("x")
            style = {"zero-shot": ":", "few-shot": "--", "transfer": "-"}[g.kind.iloc[0]]
            ax.errorbar(g.x, g.RMSE_mean, yerr=g.RMSE_std, ls=style, marker="o", ms=3, capsize=2,
                        color=colors[m], lw=1.6 if style == "-" else 1.2, label=m)
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(map(str, KS)); ax.set_xlabel("target labels k")
        ax.set_ylabel("target test RMSE (kW, log scale)"); ax.set_title(f"Davis 6y -> {tgt}"); ax.grid(alpha=.3)
        ax.set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Problem 5 - transfer (solid) vs few-shot (dashed) vs zero-shot (dotted)")
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(FIGS / "p5_rmse_vs_k.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(RESULTS / "p5_summary.csv", dtype={"k": str}))
    else:
        main()
