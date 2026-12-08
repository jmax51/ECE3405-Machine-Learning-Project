"""Problem 3 - Dimension reduction, then classification / regression.

Reducers (all UNSUPERVISED, fit on the TRAIN split only, labels never seen):
  PCA, Kernel PCA (RBF; fit on a 3,000-row train subsample because it is O(n^2)), Autoencoder, VAE (PyTorch).
d in {2, 5, 10, 15}: 2/5/10 from the spec; 15 = smallest d keeping >= 90 % PCA variance (see the
explained-variance curve).

Raw feature vectors (standardized):
  clf: FEATS_SKY_STRICT (29 dims). No measured irradiance, which would leak the sky label (see Problem 1).
  reg: FEATS_FULL + Output Power lags t-1, t-2 (36 dims). Rows without both same-day lags are dropped.
Downstream models: sky classifier (LogReg, LightGBM), Output-Power regressor (Ridge, LightGBM),
each trained on raw features vs the d reduced features. Chronological 80/20 split, seeds 0/1/2.
Intrinsic metrics: test reconstruction MSE (standardized units), explained-variance ratio (PCA, KPCA).
Visualization: t-SNE and UMAP of 3,000 test rows coloured by sky label and Output-Power tercile, with
trustworthiness scores.
Run:  python src/p3_dimred.py            (add --viz-only to redraw just the t-SNE/UMAP figure)
"""
from __future__ import annotations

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
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.decomposition import PCA, KernelPCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.manifold import TSNE, trustworthiness
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATS_FULL, FEATS_SKY_STRICT, FIGS, RESULTS, SEEDS, SKY_NAMES, TARGET, add_lags, agg,
                    chrono_split, clf_metrics, load_all, reg_metrics, regime_label, set_seed, sky_label)

warnings.filterwarnings("ignore")
CITIES = ["Davis_6y", "Amherst_3y"]
DS = [2, 5, 10, 15]
KPCA_N = 3000


# ----------------------------------------------------------------------------- autoencoders
class AE(nn.Module):
    def __init__(self, n, d, vae=False):
        super().__init__()
        self.vae = vae
        self.enc = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.mu = nn.Linear(32, d)
        self.lv = nn.Linear(32, d) if vae else None
        self.dec = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, n))

    def encode(self, x):
        return self.mu(self.enc(x))

    def forward(self, x):
        h = self.enc(x)
        mu = self.mu(h)
        if not self.vae:
            return self.dec(mu), None, None
        lv = self.lv(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        return self.dec(z), mu, lv


def fit_ae(Xtr, d, seed, vae=False, epochs=80, beta=0.01):
    set_seed(seed)
    torch.set_num_threads(2)
    nv = int(len(Xtr) * 0.1)
    Xt, Xv = torch.tensor(Xtr[:-nv], dtype=torch.float32), torch.tensor(Xtr[-nv:], dtype=torch.float32)
    m = AE(Xtr.shape[1], d, vae)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-5)
    g = torch.Generator().manual_seed(seed)
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 256):
            b = Xt[perm[i:i + 256]]
            opt.zero_grad()
            rec, mu, lv = m(b)
            loss = ((rec - b) ** 2).mean()
            if vae:  # KL term, small beta keeps the code informative (beta-VAE style)
                loss = loss + beta * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean()) / b.shape[1]
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = ((m(Xv)[0] - Xv) ** 2).mean().item()
        if vl < best - 1e-6:
            best, bad, state = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    m.load_state_dict(state)
    m.eval()
    return m


def reduce(name, Xtr, Xte, d, seed):
    """Return (Ztr, Zte, recon_mse_test, explained_var_ratio or nan)."""
    if name == "PCA":
        p = PCA(d, random_state=seed).fit(Xtr)
        Zte = p.transform(Xte)
        return p.transform(Xtr), Zte, float(((p.inverse_transform(Zte) - Xte) ** 2).mean()), float(p.explained_variance_ratio_.sum())
    if name == "KernelPCA":
        rng = np.random.default_rng(seed)
        sub = Xtr[rng.choice(len(Xtr), KPCA_N, replace=False)]
        gamma = 1.0 / Xtr.shape[1]
        kp = KernelPCA(d, kernel="rbf", gamma=gamma, fit_inverse_transform=True, alpha=0.1, random_state=seed).fit(sub)
        # explained variance in kernel feature space: top-d eigenvalues / all eigenvalues (same subsample)
        full = KernelPCA(None, kernel="rbf", gamma=gamma, eigen_solver="dense").fit(sub)
        evr = float(kp.eigenvalues_.sum() / full.eigenvalues_.sum())
        Zte = kp.transform(Xte)
        return kp.transform(Xtr), Zte, float(((kp.inverse_transform(Zte) - Xte) ** 2).mean()), evr
    m = fit_ae(Xtr, d, seed, vae=(name == "VAE"))
    with torch.no_grad():
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        Ztr, Zte = m.encode(T(Xtr)).numpy(), m.encode(T(Xte)).numpy()
        rec = float(((m(T(Xte))[0].numpy() - Xte) ** 2).mean())
    return Ztr, Zte, rec, np.nan


def downstream(task, Ztr, ytr, Zte, yte, seed, cap):
    sc = StandardScaler().fit(Ztr)
    Ztr, Zte = sc.transform(Ztr), sc.transform(Zte)
    out = {}
    if task == "clf":
        out["LogReg"] = clf_metrics(yte, LogisticRegression(max_iter=2000, class_weight="balanced").fit(Ztr, ytr).predict(Zte))
        out["LightGBM"] = clf_metrics(yte, LGBMClassifier(n_estimators=500, learning_rate=0.05, class_weight="balanced",
                                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                                          random_state=seed, verbose=-1, n_jobs=2).fit(Ztr, ytr).predict(Zte))
    else:
        out["Ridge"] = reg_metrics(yte, np.clip(Ridge(1.0).fit(Ztr, ytr / cap).predict(Zte), 0, None) * cap, cap)
        out["LightGBM"] = reg_metrics(yte, np.clip(LGBMRegressor(n_estimators=1000, learning_rate=0.03, subsample=0.8,
                                                                 subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                                                 verbose=-1, n_jobs=2).fit(Ztr, ytr / cap).predict(Zte), 0, None) * cap, cap)
    return out


def main():
    data = load_all()
    down_rows, intr_rows, curves = [], [], {}
    viz = {}
    for city in CITIES:
        df, lag = add_lags(data[city], [TARGET])
        df = df.dropna(subset=lag).reset_index(drop=True)
        tr, te = chrono_split(len(df))
        cap = df.loc[tr, TARGET].max()
        labels = {"clf": sky_label(df.CSI.values), "reg": df[TARGET].values}
        for task, feats in [("clf", FEATS_SKY_STRICT), ("reg", FEATS_FULL + lag)]:
            sc = StandardScaler().fit(df.loc[tr, feats].values)
            Xtr, Xte = sc.transform(df.loc[tr, feats].values), sc.transform(df.loc[te, feats].values)
            ytr, yte = labels[task][tr], labels[task][te]
            curves[(city, task)] = np.cumsum(PCA().fit(Xtr).explained_variance_ratio_)
            if task == "reg":
                viz[city] = (Xte, labels["clf"][te], regime_label(df[TARGET].values, tr)[0][te])
            cache_pca = {}
            for seed in SEEDS:
                for model, met in downstream(task, Xtr, ytr, Xte, yte, seed, cap).items():
                    down_rows.append({"city": city, "task": task, "reducer": "raw", "d": Xtr.shape[1],
                                      "model": model, "seed": seed, **met})
                for red in ["PCA", "KernelPCA", "AE", "VAE"]:
                    for d in DS:
                        if red == "PCA" and d in cache_pca:  # deterministic: reuse seed-0 reduction
                            Ztr, Zte, rec, evr = cache_pca[d]
                        else:
                            Ztr, Zte, rec, evr = reduce(red, Xtr, Xte, d, seed)
                            if red == "PCA":
                                cache_pca[d] = (Ztr, Zte, rec, evr)
                        intr_rows.append({"city": city, "task": task, "reducer": red, "d": d, "seed": seed,
                                          "recon_mse": rec, "explained_var": evr})
                        for model, met in downstream(task, Ztr, ytr, Zte, yte, seed, cap).items():
                            down_rows.append({"city": city, "task": task, "reducer": red, "d": d,
                                              "model": model, "seed": seed, **met})
                print(f"{city} {task} seed {seed} done", flush=True)

    pd.DataFrame(down_rows).to_csv(RESULTS / "p3_per_seed.csv", index=False)
    ds = agg(down_rows, ["city", "task", "reducer", "d", "model"])
    ds.to_csv(RESULTS / "p3_downstream.csv", index=False)
    it = agg(intr_rows, ["city", "task", "reducer", "d"])
    it.to_csv(RESULTS / "p3_intrinsic.csv", index=False)

    # ---- explained variance + reconstruction curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for (city, task), cv in curves.items():
        axes[0].plot(np.arange(1, len(cv) + 1), cv, marker=".", label=f"{city} {task} ({len(cv)} dims)")
    axes[0].axhline(0.9, ls="--", c="gray"); axes[0].set_xlabel("PCA components d"); axes[0].set_ylabel("cumulative explained variance")
    axes[0].set_title("PCA explained-variance curve (train split)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
    sub = it[(it.city == "Davis_6y") & (it.task == "reg")]
    for red, g in sub.groupby("reducer", sort=False):
        axes[1].errorbar(g.d, g.recon_mse_mean, yerr=g.recon_mse_std, marker="o", capsize=3, label=red)
    axes[1].set_xlabel("d"); axes[1].set_ylabel("test reconstruction MSE (standardized)")
    axes[1].set_title("Hold-out reconstruction error vs d (Davis, reg features)"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIGS / "p3_variance_reconstruction.png", dpi=130); plt.close(fig)

    # ---- downstream vs d
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, city in enumerate(CITIES):
        for j, (task, met, lab) in enumerate([("clf", "bal_acc", "balanced accuracy (sky, strict)"), ("reg", "RMSE", "RMSE kW (Output Power)")]):
            ax = axes[i, j]
            mdl = "LightGBM"
            q = ds[(ds.city == city) & (ds.task == task) & (ds.model == mdl)]
            for red, g in q[q.reducer != "raw"].groupby("reducer", sort=False):
                ax.errorbar(g.d, g[f"{met}_mean"], yerr=g[f"{met}_std"], marker="o", capsize=3, label=red)
            raw = q[q.reducer == "raw"].iloc[0]
            ax.axhline(raw[f"{met}_mean"], c="k", ls="--", label=f"raw ({int(raw.d)} dims)")
            ax.set_xlabel("d"); ax.set_ylabel(lab); ax.set_title(f"{city} - {mdl} on reduced features"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIGS / "p3_downstream_vs_d.png", dpi=130); plt.close(fig)

    embed_plots(viz)
    with pd.option_context("display.width", 200, "display.max_rows", 300):
        print(it[["city", "task", "reducer", "d", "recon_mse_mean", "explained_var_mean"]].round(3))
        print(ds[["city", "task", "reducer", "d", "model", "bal_acc_mean", "RMSE_mean"]].round(3))


def viz_inputs(data):
    viz = {}
    for city in CITIES:
        df, lag = add_lags(data[city], [TARGET])
        df = df.dropna(subset=lag).reset_index(drop=True)
        tr, te = chrono_split(len(df))
        feats = FEATS_FULL + lag
        sc = StandardScaler().fit(df.loc[tr, feats].values)
        viz[city] = (sc.transform(df.loc[te, feats].values), sky_label(df.CSI.values)[te],
                     regime_label(df[TARGET].values, tr)[0][te])
    return viz


def embed_plots(viz):
    """t-SNE / UMAP 2-D maps of up to 3,000 test rows per city."""
    import umap
    tw = []
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for i, city in enumerate(CITIES):
        Xte, sky, reg = viz[city]
        idx = np.random.default_rng(0).choice(len(Xte), min(3000, len(Xte)), replace=False)
        X = Xte[idx]
        embs = {"t-SNE": TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X),
                "UMAP": umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(X)}
        for j, (nm, E) in enumerate(embs.items()):
            t = trustworthiness(X, E, n_neighbors=10)
            tw.append({"city": city, "method": nm, "trustworthiness@10": t})
            for k, (lab, names, title) in enumerate([(sky[idx], SKY_NAMES, "sky condition"), (reg[idx], ["Low", "Medium", "High"], "power tercile")]):
                ax = axes[i, j * 2 + k]
                for c, n in enumerate(names):
                    m = lab == c
                    ax.scatter(E[m, 0], E[m, 1], s=3, alpha=.6, label=n)
                ax.set_title(f"{city} {nm} - {title}\ntrustworthiness {t:.3f}", fontsize=9)
                ax.set_xticks([]); ax.set_yticks([]); ax.legend(markerscale=4, fontsize=7)
    fig.suptitle("Problem 3 - 2-D embeddings of the 36-dim regression feature vector (3,000 test rows)")
    fig.tight_layout(); fig.savefig(FIGS / "p3_tsne_umap.png", dpi=120); plt.close(fig)
    pd.DataFrame(tw).to_csv(RESULTS / "p3_trustworthiness.csv", index=False)


if __name__ == "__main__":
    if "--viz-only" in sys.argv:  # re-draw only the 2-D embedding figure
        embed_plots(viz_inputs(load_all()))
    else:
        main()
