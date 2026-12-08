# PV (Solar) Power Prediction — ML Course Project

Five learning paradigms on the WPI course dataset `Further Consolidated Data, HnL.xlsx`
(9 sheets: 5 cities × 3 yr, 4 cities × 6 yr; 30-min samples 10:00–14:30).

## Setup
```bash
pip install -r requirements.txt          # Python 3.13, CPU only
# put the course file at: data/Further Consolidated Data, HnL.xlsx  (not committed)
```

## How to run
| Problem | Command | Outputs |
|---|---|---|
| 1 Classification | `python src/p1_classification.py` | `results/p1_*.csv`, `results/figures/p1_confusion_*.png` |

All shared code (loading, features, splits, metrics, torch MLP) is in `src/common.py`.

## Reproducibility
- **Splits:** chronological, first 80 % of each sheet = train, last 20 % = test (no shuffling).
  Exact row ranges and calendar periods are in `results/splits.json`.
- **Leakage controls:** scalers, tercile cut points, etc. are fit on train only. The 4 Amherst rows with
  missing Output Power (2020-07-06 10:00–11:30) are dropped.
- **Seeds:** 0, 1, 2 for every stochastic model; numbers are mean ± std over the 3 seeds.
  Deterministic models (LogReg, kNN, SVM) give std = 0.
- **Features:** Cloud Type one-hot (codes 0–12), sin/cos of hour, day-of-year and wind direction,
  clear-sky index CSI = GHI / Clearsky GHI.

---

## Problem 1 — Supervised classification
Models: Logistic Regression, kNN, SVM-RBF, Random Forest, LightGBM, XGBoost, MLP (PyTorch).
Class weights are balanced because Clear sky is ~75 % of rows. Primary metric: **balanced accuracy**.
Cities: Davis 6 yr, Amherst 3 yr, Huron / Santa Barbara / La Jolla 6 yr.

**Leakage finding.** The spec says to drop GHI and Clearsky GHI for the sky label. However,
GHI = DHI + DNI·cos(zenith) holds exactly in this data (r = 0.999999), so DHI + DNI + zenith still
reconstruct the label. Two feature sets are reported:
- `sky_spec`: drops only GHI, Clearsky GHI and CSI. About 0.99 balanced accuracy, but this is leakage.
- `sky_strict`: also drops measured DHI and DNI. This is the honest score from weather, cloud type,
  clear-sky DHI/DNI and time.

Best balanced accuracy (test set, mean over 3 seeds):

| City | sky_strict | sky_spec (leaky) | regime (L/M/H) |
|---|---|---|---|
| Davis 6y | 0.768 (MLP) | 0.991 (XGB) | 0.947 (XGB) |
| Amherst 3y | 0.824 (MLP) | 0.988 (XGB) | 0.761 (RF) |
| Huron 6y | 0.795 (LogReg) | 0.994 (LGBM) | 0.918 (XGB) |
| Santa Barbara 6y | 0.778 (LogReg) | 0.993 (LGBM) | 0.854 (LGBM) |
| La Jolla 6y | 0.802 (LogReg) | 0.992 (XGB) | 0.840 (RF) |

Full tables: `results/p1_summary.csv` (all models, mean ± std), `results/p1_per_class.csv`.

**Hardest classes.**
- Sky: Overcast ↔ Partly cloudy. Clear is easy (recall 0.90–0.97) because Cloud Type = 0 almost
  means clear. The k = 0.4 boundary between the other two sits inside one continuum of cloud
  optical depth, and the cloud-type code and humidity cannot resolve it. Overcast has the lowest F1
  (0.52–0.74): it is the rarest class (~6–9 %) and near-boundary rows split between the two labels.
- Regime: Medium is always hardest, since it has two boundaries to get wrong. Amherst is much worse
  (0.76) than the sunny CA/SD sites. Its sky is much more variable (only ~42 % clear vs ~75 % at the
  other sites), so cloud-driven swings in power often cross the tercile cuts (29.7 / 89.1 kW). It also
  has only ~2.4 years of training data, and its test period (late May–Dec 2020) is half a seasonal
  cycle.

## AI assistance disclosure
Code was written with Claude (Anthropic) as a coding assistant; all runs were executed and verified by the author.
