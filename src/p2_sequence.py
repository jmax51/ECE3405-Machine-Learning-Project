"""Problem 2 - sequence variant: very-short-term (30-min-ahead) forecast of Output Power.

Sample = window of the last K=12 consecutive rows (t-11..t) -> predict P(t+1).
- Window features per step: the engineered static features (FEATS_FULL) + P/cap + a "first row of day" flag.
  Rows are consecutive in the file, so a window may reach back into the previous afternoon (that is real
  information: the most recent observed weather).
- Known-ahead exogenous inputs for t+1 (deterministic, no measurement needed): hour/day-of-year encodings,
  solar zenith angle and the three clear-sky irradiances at t+1.
- Only targets with t and t+1 on the SAME day are used (true intraday 30-min-ahead forecast).
- Split by target row: targets in the first 80% of rows = train, last 20% = test (identical for all models).

Residual mode (" +resid"): each learned model predicts P(t+1) - smart persistence, then adds it back.
Baselines: persistence P(t+1)=P(t); smart persistence P(t)*ClearskyGHI(t+1)/ClearskyGHI(t).
Models: Ridge / LightGBM / MLP on the flattened window, LSTM, GRU, TCN (dilated causal conv), Transformer encoder.
Run:  python src/p2_sequence.py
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
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATS_FULL, FIGS, RESULTS, SEEDS, TARGET, TRAIN_FRAC, agg, load_all, reg_metrics, set_seed)

warnings.filterwarnings("ignore")
K = 12
CITIES = ["Davis_6y", "Amherst_3y"]
FUT = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "Solar Zenith Angle", "Clearsky GHI", "Clearsky DNI", "Clearsky DHI"]


def build(df: pd.DataFrame, k: int = K):
    """Return windows X (N,k,F), future exog Xf (N,Ff), y (N,), target row idx, cap, train mask."""
    n = len(df)
    cut = int(n * TRAIN_FRAC)
    train_rows = np.arange(cut)
    cap = df.loc[train_rows, TARGET].max()
    sc = StandardScaler().fit(df.loc[train_rows, FEATS_FULL].values)
    F = sc.transform(df[FEATS_FULL].values)
    p = (df[TARGET].values / cap)[:, None]
    first = (df.date.values != np.roll(df.date.values, 1)).astype(float)[:, None]
    step = np.hstack([F, p, first]).astype(np.float32)
    scf = StandardScaler().fit(df.loc[train_rows, FUT].values)
    fut = scf.transform(df[FUT].values).astype(np.float32)
    same_day = np.r_[df.date.values[1:] == df.date.values[:-1], False]
    t = np.arange(k - 1, n - 1)
    t = t[same_day[t]]
    idx = t[:, None] + np.arange(-k + 1, 1)[None, :]
    X, Xf, y = step[idx], fut[t + 1], df[TARGET].values[t + 1] / cap
    tgt = t + 1
    is_tr = tgt < cut
    # baselines (in kW)
    P = df[TARGET].values
    cs = df["Clearsky GHI"].values.astype(float)
    pers = P[t]
    smart = np.where(cs[t] > 0, P[t] * cs[t + 1] / np.maximum(cs[t], 1), P[t])
    return X, Xf, y.astype(np.float32), tgt, cap, is_tr, pers, smart


# ----------------------------------------------------------------------------- deep sequence models
class RNNNet(nn.Module):
    def __init__(self, f, ff, cell="lstm", h=64):
        super().__init__()
        R = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = R(f, h, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(h + ff, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, xf):
        o, _ = self.rnn(x)
        return self.head(torch.cat([o[:, -1], xf], 1))


class TCN(nn.Module):
    def __init__(self, f, ff, h=64):
        super().__init__()
        layers, c = [], f
        for d in (1, 2, 4):
            layers += [nn.ConstantPad1d((2 * d, 0), 0.0), nn.Conv1d(c, h, 3, dilation=d), nn.ReLU(), nn.Dropout(0.1)]
            c = h
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(h + ff, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, xf):
        z = self.net(x.transpose(1, 2))[:, :, -1]
        return self.head(torch.cat([z, xf], 1))


class TransformerNet(nn.Module):
    def __init__(self, f, ff, d=64, k=K):
        super().__init__()
        self.inp = nn.Linear(f, d)
        self.pos = nn.Parameter(torch.zeros(1, k, d))
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(d + ff, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, xf):
        z = self.enc(self.inp(x) + self.pos)[:, -1]
        return self.head(torch.cat([z, xf], 1))


def train_seq(model, X, Xf, y, seed, epochs=60, lr=1e-3, bs=256, patience=8):
    set_seed(seed)
    torch.set_num_threads(2)
    nv = int(len(X) * 0.1)  # chronological validation tail of the train part
    T = lambda a: torch.tensor(a)
    Xt, Xft, yt = T(X[:-nv]), T(Xf[:-nv]), T(y[:-nv]).view(-1, 1)
    Xv, Xfv, yv = T(X[-nv:]), T(Xf[-nv:]), T(y[-nv:]).view(-1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xt[b], Xft[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(model(Xv, Xfv), yv).item()
        if vl < best - 1e-7:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


def predict_seq(model, X, Xf):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X), torch.tensor(Xf)).view(-1).numpy()


def main():
    data = load_all()
    rows, preds = [], {}
    for city in CITIES:
        X, Xf, y, tgt, cap, is_tr, pers, smart = build(data[city])
        Xtr, Xftr, ytr = X[is_tr], Xf[is_tr], y[is_tr]
        Xte, Xfte, yte = X[~is_tr], Xf[~is_tr], y[~is_tr] * cap
        flat_tr, flat_te = np.hstack([Xtr.reshape(len(Xtr), -1), Xftr]), np.hstack([Xte.reshape(len(Xte), -1), Xfte])
        F, Ff = X.shape[2], Xf.shape[1]
        print(f"{city}: train {len(ytr)}  test {len(yte)}  window {X.shape[1:]}", flush=True)
        # residual mode: learn the correction to smart persistence, prediction = smart + correction
        base_tr, base_te = smart[is_tr] / cap, smart[~is_tr] / cap
        for seed in SEEDS:
            out = {"Persistence": pers[~is_tr], "Smart persistence": smart[~is_tr]}
            t0 = time.time()
            for mode, tgt_tr, off in [("direct", ytr, 0.0), ("residual", (ytr - base_tr).astype(np.float32), base_te)]:
                sfx = "" if mode == "direct" else " +resid"
                if seed == SEEDS[0]:
                    out["Ridge (flat window)" + sfx] = (Ridge(alpha=1.0).fit(flat_tr, tgt_tr).predict(flat_te) + off) * cap
                out["LightGBM (flat window)" + sfx] = (LGBMRegressor(
                    n_estimators=1500, learning_rate=0.02, num_leaves=31, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.5, random_state=seed, verbose=-1, n_jobs=2
                ).fit(flat_tr, tgt_tr).predict(flat_te) + off) * cap
                for name, make in [("LSTM", lambda: RNNNet(F, Ff, "lstm")), ("GRU", lambda: RNNNet(F, Ff, "gru")),
                                   ("TCN", lambda: TCN(F, Ff)), ("Transformer", lambda: TransformerNet(F, Ff))]:
                    set_seed(seed)
                    m = train_seq(make(), Xtr, Xftr, tgt_tr, seed)
                    out[name + sfx] = (predict_seq(m, Xte, Xfte) + off) * cap
            for name, yhat in out.items():
                rows.append({"city": city, "model": name, "seed": seed, **reg_metrics(yte, np.clip(yhat, 0, None), cap)})
                if seed == SEEDS[0]:
                    preds[(city, name)] = (yte, np.clip(yhat, 0, None))
            # deterministic models: copy seed-0 result to other seeds so mean/std are over 3 entries
            if seed != SEEDS[0]:
                for name in ["Ridge (flat window)", "Ridge (flat window) +resid"]:
                    r0 = next(r for r in rows if r["city"] == city and r["model"] == name and r["seed"] == SEEDS[0])
                    rows.append({**r0, "seed": seed})
            print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)

    pd.DataFrame(rows).to_csv(RESULTS / "p2_seq_per_seed.csv", index=False)
    s = agg(rows, ["city", "model"])
    s.to_csv(RESULTS / "p2_seq_summary.csv", index=False)

    fig, axes = plt.subplots(1, len(CITIES), figsize=(13, 4))
    for ax, city in zip(axes, CITIES):
        best = s[s.city == city].sort_values("RMSE_mean").iloc[0]
        y, yb = preds[(city, best.model)]
        _, yp = preds[(city, "Smart persistence")]
        st, n = len(y) // 2, 100
        ax.plot(y[st:st + n], "k.-", lw=1, ms=3, label="true")
        ax.plot(yp[st:st + n], ".-", c="gray", lw=1, ms=3, alpha=.7, label="smart persistence")
        ax.plot(yb[st:st + n], "r.-", lw=1, ms=3, label=f"{best.model}")
        ax.set_title(f"{city}: 30-min-ahead, {best.model} RMSE {best.RMSE_mean:.2f} kW")
        ax.set_xlabel("consecutive intraday test targets"); ax.set_ylabel("kW"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "p2_seq_pred_vs_truth.png", dpi=130); plt.close(fig)
    with pd.option_context("display.width", 200):
        print(s[["city", "model", "RMSE_mean", "RMSE_std", "MAE_mean", "nRMSE_mean"]].round(3))


if __name__ == "__main__":
    main()
