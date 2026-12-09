"""Problem 4 - Semi-supervised learning.

Base tasks (same-city, chronological 80/20 split, Davis 6y and Amherst 3y):
  reg : Output Power regression, static features (FEATS_FULL; no power lags, because lags ARE labels and
        would be missing for unlabeled rows). Metric: nRMSE (RMSE / train max power).
  clf : sky condition, strict features (FEATS_SKY_STRICT). Metric: macro-F1 (also balanced accuracy).
Labels: for each seed, a random p of the TRAIN rows keep their label (p in 5/10/30/50 %; 10/30/50 from the
spec, 5 % added to probe the low-label regime). The rest of train is used without labels. Test = full test split.

Methods
  supervised-only (same p % labels): Ridge / LogReg, LightGBM, MLP
  SSL:
   Self-training LightGBM  - reg: 3 rounds; a 5-model bagged LightGBM pseudo-labels the 20 % of remaining
                              unlabeled rows with the lowest ensemble std each round.
                              clf: pseudo-labels rows whose predicted probability >= 0.9 (3 rounds).
   Label spreading (clf)   - sklearn LabelSpreading, kNN graph (k=10) over labeled + unlabeled train rows.
   Mean Teacher MLP        - student MLP trained on labeled loss + consistency loss to an EMA teacher on
                              Gaussian-noised unlabeled rows (deep SSL).
   AE-pretrain MLP         - autoencoder pretrained on ALL train inputs (no labels), encoder fine-tuned with a
                              head on the labeled rows (deep SSL).
Gain = metric_SSL - metric_supervised-only (same labels), signed so that positive = SSL better.
Run:  python src/p4_semisupervised.py   (~10 min on 2 CPU cores; --plot-only redraws the figure)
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATS_FULL, FEATS_SKY_STRICT, FIGS, RESULTS, SEEDS, TARGET, agg, chrono_split, clf_metrics,
                    load_all, reg_metrics, set_seed, sky_label)

warnings.filterwarnings("ignore")
CITIES = ["Davis_6y", "Amherst_3y"]
PS = [0.05, 0.10, 0.30, 0.50]
SUP = {"reg": ["Ridge", "LightGBM", "MLP"], "clf": ["LogReg", "LightGBM", "MLP"]}
# SSL method -> the supervised-only model it is compared with (same learner, same labels)
PAIR = {"Self-training LightGBM": "LightGBM", "Label spreading": "LogReg",
        "Mean Teacher MLP": "MLP", "AE-pretrain MLP": "MLP"}


def lgbm(task, seed, n=400):
    kw = dict(n_estimators=n, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, min_child_samples=10, random_state=seed, verbose=-1, n_jobs=2)
    return LGBMRegressor(**kw) if task == "reg" else LGBMClassifier(class_weight="balanced", **kw)


# ----------------------------------------------------------------------------- deep models
class Net(nn.Module):
    def __init__(self, n, out, h=(128, 64)):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, h[0]), nn.ReLU(), nn.Linear(h[0], h[1]), nn.ReLU())
        self.head = nn.Linear(h[1], out)

    def forward(self, x):
        return self.head(self.enc(x))


def _loss(task):
    return nn.MSELoss() if task == "reg" else nn.CrossEntropyLoss()


def _t(y, task):
    return torch.tensor(y, dtype=torch.float32).view(-1, 1) if task == "reg" else torch.tensor(y, dtype=torch.long)


def fit_mlp(XL, yL, task, seed, XU=None, mode="sup", epochs=200, lam=1.0, ema=0.99, noise=0.15, enc_init=None):
    """mode: 'sup' (labeled only), 'mt' (Mean Teacher with unlabeled XU). Early stopping on a 15 % labeled holdout."""
    set_seed(seed)
    torch.set_num_threads(2)
    out = 1 if task == "reg" else 3
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(XL))
    nv = max(int(len(XL) * 0.15), 20)
    v, t = perm[:nv], perm[nv:]
    Xt, yt, Xv, yv = torch.tensor(XL[t], dtype=torch.float32), _t(yL[t], task), torch.tensor(XL[v], dtype=torch.float32), _t(yL[v], task)
    s = Net(XL.shape[1], out)
    if enc_init is not None:
        s.enc.load_state_dict(enc_init)
    teacher = Net(XL.shape[1], out)
    teacher.load_state_dict(s.state_dict())
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(s.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = _loss(task)
    XUt = torch.tensor(XU, dtype=torch.float32) if XU is not None else None
    g = torch.Generator().manual_seed(seed)
    bs = 128
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        s.train()
        idx = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = idx[i:i + bs]
            opt.zero_grad()
            loss = lf(s(Xt[b]), yt[b])
            if mode == "mt":
                ub = XUt[torch.randint(0, len(XUt), (bs * 4,), generator=g)]
                ramp = min(1.0, ep / 20)  # consistency weight ramp-up
                ps = s(ub + noise * torch.randn_like(ub))
                with torch.no_grad():
                    pt = teacher(ub + noise * torch.randn_like(ub))
                if task == "clf":
                    ps, pt = ps.softmax(1), pt.softmax(1)
                loss = loss + lam * ramp * ((ps - pt) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pt_, ps_ in zip(teacher.parameters(), s.parameters()):
                    pt_.mul_(ema).add_(ps_, alpha=1 - ema)
        model = teacher if mode == "mt" else s
        model.eval()
        with torch.no_grad():
            vl = lf(model(Xv), yv).item()
        if vl < best - 1e-6:
            best, bad, state = vl, 0, {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    m = Net(XL.shape[1], out)
    m.load_state_dict(state)
    m.eval()
    return m


def pretrain_encoder(X, seed, epochs=40):
    """Denoising autoencoder on all train inputs (no labels); returns encoder weights."""
    set_seed(seed)
    torch.set_num_threads(2)
    n = X.shape[1]
    enc = Net(n, 1).enc
    dec = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, n))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        idx = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 256):
            b = Xt[idx[i:i + 256]]
            opt.zero_grad()
            loss = ((dec(enc(b + 0.1 * torch.randn_like(b))) - b) ** 2).mean()
            loss.backward()
            opt.step()
    return enc.state_dict()


def predict(m, X, task):
    with torch.no_grad():
        o = m(torch.tensor(X, dtype=torch.float32))
    return o.view(-1).numpy() if task == "reg" else o.argmax(1).numpy()


# ----------------------------------------------------------------------------- SSL methods
def self_train_reg(XL, yL, XU, seed, rounds=3, frac=0.2, bags=5):
    rng = np.random.default_rng(seed)
    X, y, U = XL.copy(), yL.copy(), XU.copy()
    for r in range(rounds):
        preds = []
        for b in range(bags):
            i = rng.integers(0, len(X), len(X))
            preds.append(lgbm("reg", seed * 100 + r * 10 + b, n=200).fit(X[i], y[i]).predict(U))
        preds = np.array(preds)
        k = int(len(U) * frac)
        pick = np.argsort(preds.std(0))[:k]
        X, y = np.vstack([X, U[pick]]), np.r_[y, preds.mean(0)[pick]]
        U = np.delete(U, pick, 0)
    return lgbm("reg", seed).fit(X, y)


def self_train_clf(XL, yL, XU, seed, rounds=3, thr=0.9):
    X, y, U = XL.copy(), yL.copy(), XU.copy()
    for r in range(rounds):
        m = lgbm("clf", seed).fit(X, y)
        pr = m.predict_proba(U)
        pick = pr.max(1) >= thr
        if pick.sum() == 0:
            break
        X, y = np.vstack([X, U[pick]]), np.r_[y, pr.argmax(1)[pick]]
        U = U[~pick]
    return lgbm("clf", seed).fit(X, y)


def score(task, yte, yhat, cap):
    if task == "reg":
        return reg_metrics(yte, np.clip(yhat, 0, None) * cap, cap)
    m = clf_metrics(yte, yhat)
    return m


def main():
    data = load_all()
    rows = []
    for city in CITIES:
        df = data[city]
        tr, te = chrono_split(len(df))
        cap = df.loc[tr, TARGET].max()
        for task, feats in [("reg", FEATS_FULL), ("clf", FEATS_SKY_STRICT)]:
            sc = StandardScaler().fit(df.loc[tr, feats].values)  # unsupervised: uses all train inputs
            Xtr, Xte = sc.transform(df.loc[tr, feats].values), sc.transform(df.loc[te, feats].values)
            y = df[TARGET].values / cap if task == "reg" else sky_label(df.CSI.values)
            ytr, yte = y[tr], (df[TARGET].values[te] if task == "reg" else y[te])
            for seed in SEEDS:
                enc0 = pretrain_encoder(Xtr, seed)  # label-free, shared across p
                for p in PS:
                    t0 = time.time()
                    rng = np.random.default_rng(1000 * seed + int(p * 100))
                    lab = np.zeros(len(Xtr), bool)
                    lab[rng.choice(len(Xtr), int(p * len(Xtr)), replace=False)] = True
                    XL, yL, XU = Xtr[lab], ytr[lab], Xtr[~lab]
                    res = {}
                    if task == "reg":
                        res["Ridge"] = Ridge(1.0).fit(XL, yL).predict(Xte)
                        res["Self-training LightGBM"] = self_train_reg(XL, yL, XU, seed).predict(Xte)
                    else:
                        res["LogReg"] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(XL, yL).predict(Xte)
                        res["Self-training LightGBM"] = self_train_clf(XL, yL, XU, seed).predict(Xte)
                        ls_y = np.where(lab, ytr, -1)
                        res["Label spreading"] = LabelSpreading(kernel="knn", n_neighbors=10, alpha=0.2,
                                                                max_iter=50).fit(Xtr, ls_y).predict(Xte)
                    res["LightGBM"] = lgbm(task, seed).fit(XL, yL).predict(Xte)
                    res["MLP"] = predict(fit_mlp(XL, yL, task, seed), Xte, task)
                    res["Mean Teacher MLP"] = predict(fit_mlp(XL, yL, task, seed, XU=XU, mode="mt"), Xte, task)
                    res["AE-pretrain MLP"] = predict(fit_mlp(XL, yL, task, seed, enc_init=enc0), Xte, task)
                    for name, yhat in res.items():
                        kind = "SSL" if name in PAIR else "supervised"
                        rows.append({"city": city, "task": task, "p": p, "n_labeled": int(lab.sum()), "method": name,
                                     "kind": kind, "seed": seed, **score(task, yte, yhat, cap)})
                    print(f"{city} {task} seed {seed} p={p:.2f} ({lab.sum()} labels) {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(RESULTS / "p4_per_seed.csv", index=False)

    per = pd.DataFrame(rows)
    per.to_csv(RESULTS / "p4_per_seed.csv", index=False)
    s = agg(rows, ["city", "task", "p", "n_labeled", "method", "kind"])
    s.to_csv(RESULTS / "p4_summary.csv", index=False)

    # ---- gains (per seed, paired) and AUC of label-efficiency curve
    gains = []
    for (city, task), g in per.groupby(["city", "task"]):
        met, sign = ("nRMSE", -1) if task == "reg" else ("macro_f1", 1)
        for ssl, base in PAIR.items():
            a = g[g.method == ssl].set_index(["p", "seed"])[met]
            b = g[g.method == base].set_index(["p", "seed"])[met]
            if a.empty or b.empty:
                continue
            d = (sign * (a - b)).groupby("p")
            for p, v in d:
                gains.append({"city": city, "task": task, "ssl": ssl, "vs": base, "p": p,
                              "gain_mean": v.mean(), "gain_std": v.std(ddof=0)})
    pd.DataFrame(gains).to_csv(RESULTS / "p4_gains.csv", index=False)

    auc = []
    for (city, task, method), g in s.groupby(["city", "task", "method"]):
        met = "nRMSE_mean" if task == "reg" else "macro_f1_mean"
        g = g[g.p.isin([0.1, 0.3, 0.5])].sort_values("p")
        val = g[met].values if task == "clf" else 1 - g[met].values  # higher = better for both
        auc.append({"city": city, "task": task, "method": method,
                    "AUC_10-50%": float(np.trapezoid(val, g.p.values) / (0.5 - 0.1)),
                    "metric": "macro-F1" if task == "clf" else "1 - nRMSE"})
    pd.DataFrame(auc).to_csv(RESULTS / "p4_auc.csv", index=False)

    plot_curves(s)
    with pd.option_context("display.width", 200, "display.max_rows", 300):
        print(s[["city", "task", "p", "method", "nRMSE_mean", "macro_f1_mean"]].round(4))
        print(pd.DataFrame(gains).round(4))


COLORS = {"Ridge": "#1f77b4", "LogReg": "#1f77b4", "LightGBM": "#2ca02c", "MLP": "#d62728",
          "Self-training LightGBM": "#2ca02c", "Label spreading": "#1f77b4",
          "Mean Teacher MLP": "#d62728", "AE-pretrain MLP": "#9467bd"}


def plot_curves(s):
    """Label-efficiency curves. Colour = learner family; dashed = supervised-only, solid = SSL."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for i, city in enumerate(CITIES):
        for j, (task, met, lab) in enumerate([("reg", "nRMSE", "test nRMSE (lower = better)"),
                                              ("clf", "macro_f1", "test macro-F1, sky strict (higher = better)")]):
            ax = axes[i, j]
            q = s[(s.city == city) & (s.task == task)]
            for m in SUP[task] + [k for k in PAIR if k in set(q.method)]:
                g = q[q.method == m].sort_values("p")
                ls, mk = ("-", "o") if m in PAIR else ("--", "s")
                ax.errorbar(g.p * 100, g[f"{met}_mean"], yerr=g[f"{met}_std"], ls=ls, marker=mk, capsize=3,
                            color=COLORS[m], alpha=1 if m != "AE-pretrain MLP" else .8,
                            mfc="white" if m == "Mean Teacher MLP" else None, label=m)
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xticks([5, 10, 30, 50]); ax.set_xticklabels(["5", "10", "30", "50"])
            ax.set_xlabel("% of training rows labeled"); ax.set_ylabel(lab)
            ax.set_title(f"{city} - {task}  (solid = SSL, dashed = supervised-only)")
            ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGS / "p4_label_efficiency.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_curves(pd.read_csv(RESULTS / "p4_summary.csv"))
    else:
        main()
