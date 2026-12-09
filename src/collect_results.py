"""Collect the headline metrics of all 5 problems into results/results.json and results/results.csv.
Run after the 5 problem scripts:  python src/collect_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, SEEDS


def best(df, by, metric, lower):
    return df.sort_values(f"{metric}_mean", ascending=lower).groupby(by, sort=False).head(1)


def main():
    rows = []
    add = lambda **kw: rows.append(kw)

    p1 = pd.read_csv(RESULTS / "p1_summary.csv")
    for _, r in best(p1, ["city", "task"], "bal_acc", False).iterrows():
        add(problem="P1 classification", setting=f"{r.city} / {r.task}", method=r.model, metric="balanced_accuracy",
            mean=r.bal_acc_mean, std=r.bal_acc_std, extra=f"macro_F1={r.macro_f1_mean:.3f}")

    p2 = pd.read_csv(RESULTS / "p2_summary.csv")
    for _, r in best(p2, ["setup", "city", "features"], "RMSE", True).iterrows():
        add(problem="P2 regression", setting=f"{r.setup} / {r.city} / {r.features}", method=r.model, metric="RMSE_kW",
            mean=r.RMSE_mean, std=r.RMSE_std, extra=f"nRMSE={r.nRMSE_mean:.4f}, MAE={r.MAE_mean:.2f}")
    p2s = pd.read_csv(RESULTS / "p2_seq_summary.csv")
    for _, r in best(p2s, ["city"], "RMSE", True).iterrows():
        add(problem="P2 regression", setting=f"sequence K=12, 30-min ahead / {r.city}", method=r.model, metric="RMSE_kW",
            mean=r.RMSE_mean, std=r.RMSE_std, extra=f"nRMSE={r.nRMSE_mean:.4f}, MAE={r.MAE_mean:.2f}")

    p3 = pd.read_csv(RESULTS / "p3_downstream.csv")
    p3 = p3[p3.model == "LightGBM"]
    for (city, task), g in p3.groupby(["city", "task"], sort=False):
        met, lower = ("bal_acc", False) if task == "clf" else ("RMSE", True)
        raw = g[g.reducer == "raw"].iloc[0]
        red = best(g[g.reducer != "raw"], ["city"], met, lower).iloc[0]
        add(problem="P3 dimension reduction", setting=f"{city} / {task} / raw {int(raw.d)} dims", method="LightGBM (raw)",
            metric=met, mean=raw[f"{met}_mean"], std=raw[f"{met}_std"], extra="")
        add(problem="P3 dimension reduction", setting=f"{city} / {task} / best reduced", method=f"{red.reducer} d={int(red.d)} + LightGBM",
            metric=met, mean=red[f"{met}_mean"], std=red[f"{met}_std"], extra="")

    g4 = pd.read_csv(RESULTS / "p4_gains.csv")
    for _, r in g4[(g4.ssl == "Self-training LightGBM") & (g4.p == 0.10)].iterrows():
        add(problem="P4 semi-supervised", setting=f"{r.city} / {r.task} / 10% labels", method="Self-training LightGBM vs LightGBM",
            metric="gain (" + ("macro-F1" if r.task == "clf" else "-nRMSE") + ")", mean=r.gain_mean, std=r.gain_std, extra="positive = SSL better")

    t5 = pd.read_csv(RESULTS / "p5_table.csv", dtype={"k": str})
    s5 = pd.read_csv(RESULTS / "p5_summary.csv", dtype={"k": str})
    for _, r in t5.iterrows():
        m = r.transfer.split(":")[0]
        q = s5[(s5.target == r.target) & (s5.k == r.k) & (s5.method == m)].iloc[0]
        add(problem="P5 transfer", setting=f"Davis6y -> {r.target} / k={r.k}", method=m, metric="RMSE_kW",
            mean=q.RMSE_mean, std=q.RMSE_std,
            extra=f"gain vs few-shot={r.gain_vs_fewshot_kW:.2f} kW, vs zero-shot={r.gain_vs_zeroshot_kW:.2f} kW")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "results.csv", index=False)
    with open(RESULTS / "results.json", "w") as f:
        json.dump({"seeds": list(SEEDS), "split": "chronological 80/20 (see splits.json)",
                   "results": df.to_dict(orient="records")}, f, indent=2, default=float)
    print(df.to_string())


if __name__ == "__main__":
    main()
