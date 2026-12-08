"""Shared data loading, feature engineering, splitting and metrics for all 5 problems.

Conventions used everywhere in this repo
- Splits are CHRONOLOGICAL (rows are already in time order): first 80% train, last 20% test.
- Scalers / bins / thresholds are fit on the TRAIN part only (no leakage).
- Seeds: SEEDS = (0, 1, 2); every number is reported as mean +/- std over these seeds.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Further Consolidated Data, HnL.xlsx"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
CACHE = ROOT / "data" / "_cache.pkl"
SEEDS = (0, 1, 2)
TRAIN_FRAC = 0.8

# Short names -> sheet names in the workbook
SHEETS = {
    "Amherst_3y": "Amhst 5hr-daily '18-'20",
    "Davis_3y": "Davis 5hr-daily '14-'16",
    "Huron_3y": "Huron 5hr-daily '14-'16",
    "SantaBarbara_3y": "Snt.Barb 5hr-daily '14-'16",
    "LaJolla_3y": "LaJolla 5hr-daily '14-'16",
    "Davis_6y": "Davis 5hr-daily '11-'16",
    "Huron_6y": "Huron 5hr-daily '11-'16",
    "SantaBarbara_6y": "Snt.Barb 5hr-daily '11-'16",
    "LaJolla_6y": "LaJolla 5hr-daily '11-'16",
}

TIME_COLS = ["Year", "Month", "Day", "Hour", "Minute"]
IRR_COLS = ["DHI", "DNI", "GHI"]
CLEARSKY_COLS = ["Clearsky DHI", "Clearsky DNI", "Clearsky GHI"]
WEATHER_COLS = ["Dew Point", "Solar Zenith Angle", "Surface Albedo", "Wind Speed",
                "Precipitable Water", "Wind Direction", "Relative Humidity",
                "Temperature", "Pressure"]
TARGET = "Output Power"
CLOUD_CODES = list(range(13))  # NSRDB codes 0..12 -> fixed one-hot width across cities
RAW_INPUTS = TIME_COLS + IRR_COLS + CLEARSKY_COLS + ["Cloud Type"] + WEATHER_COLS  # the 21 inputs


# --------------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


# --------------------------------------------------------------------------- loading
def load_all() -> dict[str, pd.DataFrame]:
    """Load all 9 sheets (cached as pickle after first read), cleaned + featurized."""
    if CACHE.exists():
        raw = pd.read_pickle(CACHE)
    else:
        raw = pd.read_excel(DATA_FILE, sheet_name=list(SHEETS.values()))
        pd.to_pickle(raw, CACHE)
    return {k: featurize(clean(raw[v])) for k, v in SHEETS.items()}


def load(city: str) -> pd.DataFrame:
    return load_all()[city]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].copy()
    # Amherst has 4 consecutive missing Output Power rows (2020-07-06 10:00-11:30).
    # They are DROPPED (not interpolated) so no imputed value ever reaches train or test.
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    return df


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    date = pd.to_datetime(dict(year=df.Year, month=df.Month, day=df.Day))
    df["DOY"] = date.dt.dayofyear
    hour = df.Hour + df.Minute / 60.0
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * df.DOY / 365.25), np.cos(2 * np.pi * df.DOY / 365.25)
    df["wdir_sin"], df["wdir_cos"] = np.sin(np.radians(df["Wind Direction"])), np.cos(np.radians(df["Wind Direction"]))
    cs = df["Clearsky GHI"].replace(0, np.nan)
    df["CSI"] = (df.GHI / cs).fillna(0).clip(0, 1.2)  # clear-sky index k
    for c in CLOUD_CODES:
        df[f"cloud_{c}"] = (df["Cloud Type"] == c).astype(np.float32)
    # date key used to keep lags/windows inside one day (rows jump overnight)
    df["date"] = date
    return df


# --------------------------------------------------------------------------- feature sets
CLOUD_OH = [f"cloud_{c}" for c in CLOUD_CODES]
TIME_ENC = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
WEATHER_ENC = [c for c in WEATHER_COLS if c != "Wind Direction"] + ["wdir_sin", "wdir_cos"]

# Full regression feature set: 21 raw inputs with Cloud Type one-hot, cyclic time, CSI
FEATS_FULL = TIME_ENC + IRR_COLS + CLEARSKY_COLS + ["CSI"] + WEATHER_ENC + CLOUD_OH
# Sky-condition classification, spec-compliant: drop GHI, Clearsky GHI, CSI (label sources)
FEATS_SKY_SPEC = TIME_ENC + ["DHI", "DNI", "Clearsky DHI", "Clearsky DNI"] + WEATHER_ENC + CLOUD_OH
# Sky-condition classification, strict: also drop measured DHI/DNI, because
# GHI = DHI + DNI*cos(zenith) holds exactly (r=0.999999), so they reconstruct the label.
FEATS_SKY_STRICT = TIME_ENC + ["Clearsky DHI", "Clearsky DNI"] + WEATHER_ENC + CLOUD_OH


def chrono_split(n: int, frac: float = TRAIN_FRAC) -> tuple[np.ndarray, np.ndarray]:
    cut = int(n * frac)
    return np.arange(cut), np.arange(cut, n)


def add_lags(df: pd.DataFrame, cols: list[str], lags=(1, 2)) -> tuple[pd.DataFrame, list[str]]:
    """Lag features computed WITHIN a day (first rows of each day get NaN -> dropped by caller)."""
    df = df.copy()
    names = []
    for c in cols:
        for L in lags:
            n = f"{c}_lag{L}"
            df[n] = df.groupby("date")[c].shift(L)
            names.append(n)
    return df, names


# --------------------------------------------------------------------------- labels
SKY_NAMES = ["Overcast", "Partly cloudy", "Clear"]


def sky_label(csi: np.ndarray) -> np.ndarray:
    """0 = Overcast (k<0.4), 1 = Partly cloudy (0.4<=k<0.85), 2 = Clear (k>=0.85)."""
    return np.digitize(csi, [0.4, 0.85])


REGIME_NAMES = ["Low", "Medium", "High"]


def regime_label(power: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tercile bins of Output Power; cut points fit on the TRAIN part of that city only."""
    q = np.quantile(power[train_idx], [1 / 3, 2 / 3])
    return np.digitize(power, q), q


# --------------------------------------------------------------------------- metrics
def reg_metrics(y, yhat, scale: float) -> dict:
    """RMSE/MAE in kW, plus nRMSE/nMAE = metric / scale (scale = city's train max power)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    mae = float(np.mean(np.abs(y - yhat)))
    return {"RMSE": rmse, "MAE": mae, "nRMSE": rmse / scale, "nMAE": mae / scale}


def clf_metrics(y, yhat) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    return {"acc": accuracy_score(y, yhat),
            "bal_acc": balanced_accuracy_score(y, yhat),
            "macro_f1": f1_score(y, yhat, average="macro")}


def agg(rows: list[dict], keys: list[str]) -> pd.DataFrame:
    """Aggregate per-seed rows into mean/std per `keys` group."""
    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if c not in keys + ["seed"] and np.issubdtype(df[c].dtype, np.number)]
    g = df.groupby(keys, sort=False)[metric_cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).reset_index()
    return out


# --------------------------------------------------------------------------- torch MLP
def torch_mlp(in_dim: int, out_dim: int, hidden=(128, 64), dropout=0.1):
    import torch.nn as nn
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def train_torch(model, Xtr, ytr, task: str, seed: int, epochs=60, lr=1e-3, bs=256, wd=1e-4,
                val_frac=0.1, patience=8, class_weight=None):
    """Generic trainer with a chronological validation tail for early stopping."""
    import torch
    import torch.nn as nn
    set_seed(seed)
    torch.set_num_threads(2)
    nv = int(len(Xtr) * val_frac)
    Xt, yt = torch.tensor(Xtr[:-nv], dtype=torch.float32), ytr[:-nv]
    Xv, yv = torch.tensor(Xtr[-nv:], dtype=torch.float32), ytr[-nv:]
    if task == "clf":
        yt, yv = torch.tensor(yt, dtype=torch.long), torch.tensor(yv, dtype=torch.long)
        w = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=w)
    else:
        yt, yv = torch.tensor(yt, dtype=torch.float32).view(-1, 1), torch.tensor(yv, dtype=torch.float32).view(-1, 1)
        loss_fn = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)  # shuffling mini-batches INSIDE train is fine
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xv), yv).item()
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def torch_predict(model, X, task: str):
    import torch
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32))
    return out.argmax(1).numpy() if task == "clf" else out.view(-1).numpy()
