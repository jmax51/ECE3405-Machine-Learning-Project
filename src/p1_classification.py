"""Problem 1 - Supervised classification.

Tasks
  sky_strict : sky condition (Overcast / Partly cloudy / Clear from k = GHI/Clearsky GHI),
               features exclude ALL measured irradiance (GHI, DHI, DNI) and CSI.
  sky_spec   : same label, spec-compliant features (only GHI, Clearsky GHI, CSI dropped).
               Kept to show the leakage: GHI = DHI + DNI*cos(zenith) exactly.
  regime     : generation regime Low / Medium / High (terciles of Output Power, cut points
               fit on that city's TRAIN part), features = all 21 inputs (one-hot cloud, cyclic time, CSI).

Protocol: same-city, chronological 80/20 split, scaler fit on train, seeds 0/1/2.
Run:  python src/p1_classification.py
"""
from __future__ import annotations

import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import (FEATS_FULL, FEATS_SKY_SPEC, FEATS_SKY_STRICT, FIGS, REGIME_NAMES, RESULTS, SEEDS,
                    SKY_NAMES, TARGET, agg, chrono_split, clf_metrics, load_all, regime_label, save_json,
                    set_seed, sky_label, torch_mlp, torch_predict, train_torch)

warnings.filterwarnings("ignore")
CITIES = ["Davis_6y", "Amherst_3y", "Huron_6y", "SantaBarbara_6y", "LaJolla_6y"]
TASKS = {"sky_strict": FEATS_SKY_STRICT, "sky_spec": FEATS_SKY_SPEC, "regime": FEATS_FULL}


def models(seed: int):
    """name -> (factory, needs_seed_variation). Deterministic models run once and are copied to all seeds."""
    return {
        "LogReg": (lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), False),
        "kNN": (lambda: KNeighborsClassifier(n_neighbors=25, weights="distance"), False),
        "SVM-RBF": (lambda: SVC(C=3.0, gamma="scale", class_weight="balanced"), False),
        "RandomForest": (lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=2,
                                                        class_weight="balanced", random_state=seed), True),
        "LightGBM": (lambda: LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31,
                                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                            class_weight="balanced", random_state=seed, verbose=-1, n_jobs=2), True),
        "XGBoost": (lambda: XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                                          colsample_bytree=0.8, random_state=seed, n_jobs=2,
                                          tree_method="hist"), True),
        "MLP (torch)": (None, True),
    }


def run():
    data = load_all()
    rows, preds = [], {}
    splits = {}
    for city in CITIES:
        df = data[city]
        tr, te = chrono_split(len(df))
        splits[city] = {"n": len(df), "train": [0, int(tr[-1])], "test": [int(te[0]), int(te[-1])],
                        "train_period": f"{df.date.iloc[0].date()} .. {df.date.iloc[tr[-1]].date()}",
                        "test_period": f"{df.date.iloc[te[0]].date()} .. {df.date.iloc[-1].date()}"}
        for task, feats in TASKS.items():
            if task.startswith("sky"):
                y = sky_label(df.CSI.values)
            else:
                y, q = regime_label(df[TARGET].values, tr)
                splits[city]["regime_cuts_kW"] = q.tolist()
            sc = StandardScaler().fit(df.loc[tr, feats].values)
            Xtr, Xte = sc.transform(df.loc[tr, feats].values), sc.transform(df.loc[te, feats].values)
            ytr, yte = y[tr], y[te]
            cw = compute_class_weight("balanced", classes=np.arange(3), y=ytr)
            cache = {}
            for seed in SEEDS:
                set_seed(seed)
                for name, (make, seeded) in models(seed).items():
                    if not seeded and name in cache:
                        yhat, secs = cache[name]
                    else:
                        t0 = time.time()
                        if name == "MLP (torch)":
                            m = train_torch(torch_mlp(Xtr.shape[1], 3), Xtr, ytr, "clf", seed, class_weight=cw)
                            yhat = torch_predict(m, Xte, "clf")
                        else:
                            m = make()
                            if name == "XGBoost":
                                m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
                            else:
                                m.fit(Xtr, ytr)
                            yhat = m.predict(Xte)
                        secs = time.time() - t0
                        cache[name] = (yhat, secs)
                    rows.append({"city": city, "task": task, "model": name, "seed": seed, "fit_s": secs,
                                 **clf_metrics(yte, yhat)})
                    if seed == 0:
                        preds[(city, task, name)] = (yte, yhat)
                print(f"{city:16s} {task:10s} seed {seed} done", flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(RESULTS / "p1_per_seed.csv", index=False)
    summary = agg(rows, ["city", "task", "model"])
    summary.to_csv(RESULTS / "p1_summary.csv", index=False)
    save_json(splits, RESULTS / "splits.json")

    # ---- best model per (city, task) by balanced accuracy -> confusion matrix + per-class report
    best = summary.loc[summary.groupby(["city", "task"])["bal_acc_mean"].idxmax()]
    best.to_csv(RESULTS / "p1_best.csv", index=False)
    reports = []
    for _, r in best.iterrows():
        yte, yhat = preds[(r.city, r.task, r.model)]
        names = REGIME_NAMES if r.task == "regime" else SKY_NAMES
        rep = classification_report(yte, yhat, labels=[0, 1, 2], target_names=names, output_dict=True, zero_division=0)
        for cls in names:
            reports.append({"city": r.city, "task": r.task, "model": r.model, "class": cls,
                            "support": rep[cls]["support"], "precision": rep[cls]["precision"],
                            "recall": rep[cls]["recall"], "f1": rep[cls]["f1-score"]})
    pd.DataFrame(reports).to_csv(RESULTS / "p1_per_class.csv", index=False)

    for task in TASKS:
        fig, axes = plt.subplots(1, len(CITIES), figsize=(4.2 * len(CITIES), 4))
        for ax, city in zip(axes, CITIES):
            r = best[(best.city == city) & (best.task == task)].iloc[0]
            yte, yhat = preds[(city, task, r.model)]
            names = REGIME_NAMES if task == "regime" else SKY_NAMES
            cm = confusion_matrix(yte, yhat, labels=[0, 1, 2], normalize="true")
            ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, colorbar=False, values_format=".2f", cmap="Blues")
            ax.set_title(f"{city}\n{r.model}  bal-acc {r.bal_acc_mean:.3f}", fontsize=10)
            ax.tick_params(axis="x", labelrotation=30)
        fig.suptitle(f"Problem 1 - {task}: row-normalized confusion matrices (seed 0, test set)")
        fig.tight_layout()
        fig.savefig(FIGS / f"p1_confusion_{task}.png", dpi=130)
        plt.close(fig)
    return summary


if __name__ == "__main__":
    s = run()
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(s[["city", "task", "model", "bal_acc_mean", "bal_acc_std", "macro_f1_mean", "acc_mean"]].round(3))
