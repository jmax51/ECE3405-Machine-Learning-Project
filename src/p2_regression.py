"""Problem 2 - Supervised regression of Output Power (static / tabular part).

Setups
  same_city  : chronological 80/20 on one sheet (Davis 6y, Amherst 3y, Huron/SB/LaJolla 6y).
               Two feature sets: `static` (21 inputs, engineered) and `static+lag` (+ Output Power t-1, t-2
               within the same day; rows without both lags are dropped from train AND test for that set).
  ablation   : 3-year vs 6-year history. Same test rows for both (last 20% of the 3y sheet,
               2016-05-26..2016-12-31); 3y model trains on 2014-01-01..2016-05-25, 6y on 2011-01-01..2016-05-25.
  cross_city : zero-shot. Train on Davis 6y (its train split), test on the test split of Huron / Santa Barbara /
               La Jolla 6y and Amherst 3y. Per-city normalization: inputs standardized with each city's OWN
               train statistics (unsupervised), target = P / P_cap where P_cap = that city's train-split max power
               (a stand-in for nameplate capacity); predictions are rescaled to kW with the target's P_cap.

Metrics: RMSE, MAE (kW) and nRMSE, nMAE (divided by the city's train-split max power), mean +/- std over seeds 0,1,2.
Run:  python src/p2_regression.py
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
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATS_FULL, FIGS, RESULTS, SEEDS, TARGET, add_lags, agg, chrono_split, load_all,
                    reg_metrics, set_seed, torch_mlp, torch_predict, train_torch)

warnings.filterwarnings("ignore")
SAME_CITIES = ["Davis_6y", "Amherst_3y", "Huron_6y", "SantaBarbara_6y", "LaJolla_6y"]
CROSS_TARGETS = ["Huron_6y", "SantaBarbara_6y", "LaJolla_6y", "Amherst_3y"]


def model_zoo(seed: int):
    """name -> (factory, seeded). 'GHI-linear' is a physics-style baseline using GHI only."""
    return {
        "GHI-linear": (lambda: LinearRegression(), False),
        "Ridge": (lambda: Ridge(alpha=1.0), False),
        "kNN": (lambda: KNeighborsRegressor(n_neighbors=15, weights="distance"), False),
        "RandomForest": (lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                                       n_jobs=2, random_state=seed), True),
        "LightGBM": (lambda: LGBMRegressor(n_estimators=1500, learning_rate=0.02, num_leaves=31, subsample=0.8,
                                           subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                                           random_state=seed, verbose=-1, n_jobs=2), True),
        "XGBoost": (lambda: XGBRegressor(n_estimators=1500, learning_rate=0.02, max_depth=6, subsample=0.8,
                                         colsample_bytree=0.8, min_child_weight=3, random_state=seed, n_jobs=2,
                                         tree_method="hist"), True),
        "MLP (torch)": (None, True),
    }


def fit_predict(name, make, Xtr, ytr, Xte, seed, ghi_col=None):
    """Targets are scaled to [0,~1] by the caller; returns predictions in the same scale."""
    if name == "GHI-linear":
        m = make().fit(Xtr[:, [ghi_col]], ytr)
        return m.predict(Xte[:, [ghi_col]])
    if name == "MLP (torch)":
        m = train_torch(torch_mlp(Xtr.shape[1], 1, hidden=(256, 128, 64)), Xtr, ytr, "reg", seed,
                        epochs=150, lr=1e-3, patience=15)
        return torch_predict(m, Xte, "reg")
    return make().fit(Xtr, ytr).predict(Xte)


def run_block(Xtr, ytr, Xte, yte_kw, cap_tr, cap_te, ghi_col, tag: dict, rows, preds=None, models=None):
    """Fit every model for every seed. y given as P/cap_tr; predictions rescaled with cap_te."""
    cache = {}
    for seed in SEEDS:
        set_seed(seed)
        for name, (make, seeded) in model_zoo(seed).items():
            if models and name not in models:
                continue
            if not seeded and name in cache:
                yhat, secs = cache[name]
            else:
                t0 = time.time()
                yhat = np.clip(fit_predict(name, make, Xtr, ytr, Xte, seed, ghi_col), 0, None) * cap_te
                secs = time.time() - t0
                cache[name] = (yhat, secs)
            rows.append({**tag, "model": name, "seed": seed, "fit_s": secs, **reg_metrics(yte_kw, yhat, cap_te)})
            if preds is not None and seed == 0:
                preds[(*tag.values(), name)] = (yte_kw, yhat)


def prep(df, feats, idx_tr, idx_te):
    sc = StandardScaler().fit(df.loc[idx_tr, feats].values)
    return sc.transform(df.loc[idx_tr, feats].values), sc.transform(df.loc[idx_te, feats].values)


def same_city(data, rows, preds):
    for city in SAME_CITIES:
        base = data[city]
        dl, lag_names = add_lags(base, [TARGET])
        for fset in ["static", "static+lag"]:
            if fset == "static":
                df, feats = base, FEATS_FULL
                tr, te = chrono_split(len(df))
            else:
                # same split boundary as `static`, then drop rows lacking both lags (first 2 of each day)
                tr0, te0 = chrono_split(len(dl))
                ok = dl[lag_names].notna().all(1).values
                tr, te = tr0[ok[tr0]], te0[ok[te0]]
                df, feats = dl, FEATS_FULL + lag_names
            cap = df.loc[tr, TARGET].max()
            Xtr, Xte = prep(df, feats, tr, te)
            run_block(Xtr, df.loc[tr, TARGET].values / cap, Xte, df.loc[te, TARGET].values, cap, cap,
                      feats.index("GHI"), {"setup": "same_city", "city": city, "features": fset}, rows, preds)
            print(f"same_city {city:16s} {fset} done", flush=True)


def ablation(data, rows):
    for c in ["Davis", "Huron", "SantaBarbara", "LaJolla"]:
        d3, d6 = data[f"{c}_3y"], data[f"{c}_6y"]
        _, te3 = chrono_split(len(d3))
        t0 = d3.date.iloc[te3[0]]
        test = d3.iloc[te3]
        for hist, src in [("3y", d3), ("6y", d6)]:
            tr = src[src.date < t0]
            cap = tr[TARGET].max()
            sc = StandardScaler().fit(tr[FEATS_FULL].values)
            run_block(sc.transform(tr[FEATS_FULL].values), tr[TARGET].values / cap,
                      sc.transform(test[FEATS_FULL].values), test[TARGET].values, cap, cap,
                      FEATS_FULL.index("GHI"), {"setup": "ablation", "city": c, "features": f"static/{hist}"},
                      rows, models=["Ridge", "LightGBM", "XGBoost", "MLP (torch)"])
            print(f"ablation {c} {hist} (train n={len(tr)}) done", flush=True)


def cross_city(data, rows, preds):
    src = data["Davis_6y"]
    tr, _ = chrono_split(len(src))
    cap_s = src.loc[tr, TARGET].max()
    sc_s = StandardScaler().fit(src.loc[tr, FEATS_FULL].values)
    Xtr = sc_s.transform(src.loc[tr, FEATS_FULL].values)
    ytr = src.loc[tr, TARGET].values / cap_s
    for tgt in CROSS_TARGETS:
        d = data[tgt]
        ttr, tte = chrono_split(len(d))
        cap_t = d.loc[ttr, TARGET].max()  # capacity proxy only; no target labels used for fitting
        sc_t = StandardScaler().fit(d.loc[ttr, FEATS_FULL].values)  # per-city input normalization
        Xte = sc_t.transform(d.loc[tte, FEATS_FULL].values)
        run_block(Xtr, ytr, Xte, d.loc[tte, TARGET].values, cap_s, cap_t, FEATS_FULL.index("GHI"),
                  {"setup": "cross_city", "city": f"Davis6y->{tgt}", "features": "static/per-city-norm"}, rows, preds)
        print(f"cross_city -> {tgt} done", flush=True)


def learning_curve(data):
    """RMSE vs amount of (chronologically earliest) training data, Davis 6y, fixed test set."""
    df = data["Davis_6y"]
    tr, te = chrono_split(len(df))
    out = []
    for frac in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
        sub = tr[-int(len(tr) * frac):]  # most recent `frac` of the training period
        cap = df.loc[sub, TARGET].max()
        Xtr, Xte = prep(df, FEATS_FULL, sub, te)
        rows = []
        run_block(Xtr, df.loc[sub, TARGET].values / cap, Xte, df.loc[te, TARGET].values, cap, cap,
                  FEATS_FULL.index("GHI"), {"frac": frac, "n_train": len(sub)}, rows,
                  models=["Ridge", "LightGBM", "MLP (torch)"])
        out += rows
    lc = agg(out, ["frac", "n_train", "model"])
    lc.to_csv(RESULTS / "p2_learning_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, g in lc.groupby("model", sort=False):
        ax.errorbar(g.n_train, g.RMSE_mean, yerr=g.RMSE_std, marker="o", capsize=3, label=m)
    ax.set_xscale("log"); ax.set_xlabel("training samples (most recent part of train period)")
    ax.set_ylabel("test RMSE (kW)"); ax.set_title("Problem 2 learning curve - Davis 6y, static features")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIGS / "p2_learning_curve.png", dpi=130)
    plt.close(fig)


def plots(summary, preds, data):
    best = summary[summary.setup == "same_city"].sort_values("RMSE_mean").groupby(["city", "features"]).head(1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for col, city in enumerate(["Davis_6y", "Amherst_3y"]):
        r = best[(best.city == city) & (best.features == "static")].iloc[0]
        y, yhat = preds[("same_city", city, "static", r.model)]
        ax = axes[0, col]
        ax.scatter(y, yhat, s=3, alpha=.3)
        lim = [0, max(y.max(), yhat.max())]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("true Output Power (kW)"); ax.set_ylabel("predicted (kW)")
        ax.set_title(f"{city} - {r.model} (static): RMSE {r.RMSE_mean:.2f} kW")
        ax = axes[1, col]
        n = 110  # ~10 days of 30-min daytime samples
        start = len(y) // 2
        ax.plot(y[start:start + n], "k.-", lw=1, ms=3, label="true")
        ax.plot(yhat[start:start + n], "r.-", lw=1, ms=3, label="predicted")
        ax.set_xlabel("test sample (10 consecutive days, 10:00-14:30)"); ax.set_ylabel("kW"); ax.legend()
    fig.suptitle("Problem 2 - prediction vs truth, same-city chronological test set (seed 0)")
    fig.tight_layout(); fig.savefig(FIGS / "p2_pred_vs_truth.png", dpi=130); plt.close(fig)


def main():
    data = load_all()
    rows, preds = [], {}
    same_city(data, rows, preds)
    ablation(data, rows)
    cross_city(data, rows, preds)
    pd.DataFrame(rows).to_csv(RESULTS / "p2_per_seed.csv", index=False)
    summary = agg(rows, ["setup", "city", "features", "model"])
    summary.to_csv(RESULTS / "p2_summary.csv", index=False)
    plots(summary, preds, data)
    learning_curve(data)
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(summary[["setup", "city", "features", "model", "RMSE_mean", "RMSE_std", "MAE_mean", "nRMSE_mean"]].round(3))


if __name__ == "__main__":
    main()
