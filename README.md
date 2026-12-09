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
| 2 Regression (tabular, ablation, cross-city) | `python src/p2_regression.py` (~45 min on 2 CPU cores) | `results/p2_summary.csv`, `p2_learning_curve.csv`, `figures/p2_pred_vs_truth.png`, `figures/p2_learning_curve.png` |
| 2 Regression (sequence, K=12) | `python src/p2_sequence.py` (~25 min) | `results/p2_seq_summary.csv`, `figures/p2_seq_pred_vs_truth.png` |
| 3 Dimension reduction | `python src/p3_dimred.py` (~30 min; `--viz-only` redraws t-SNE/UMAP) | `results/p3_intrinsic.csv`, `p3_downstream.csv`, `p3_trustworthiness.csv`, `figures/p3_*.png` |
| 4 Semi-supervised | `python src/p4_semisupervised.py` (~10 min) | `results/p4_summary.csv`, `p4_gains.csv`, `p4_auc.csv`, `figures/p4_label_efficiency.png` |
| 5 Transfer | `python src/p5_transfer.py` (~15 min) | `results/p5_table.csv`, `p5_summary.csv`, `figures/p5_rmse_vs_k.png` |
| All headline metrics | `python src/collect_results.py` | `results/results.json`, `results/results.csv` |

Per-seed results for every problem are in `results/p*_per_seed.csv`. Scripts with `--plot-only` / `--viz-only`
flags redraw their figures from saved CSVs without retraining.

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
- **Environment:** all reported numbers come from Python 3.13 on a 2-core CPU Linux machine (no GPU),
  using the exact package versions pinned in `requirements.txt`. PyTorch runs with
  `torch.use_deterministic_algorithms`. Multi-threaded tree libraries can differ in the last decimal
  on other hardware.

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

## Problem 2 — Supervised regression (Output Power, kW)
Models: GHI-only linear (physics-style baseline), Ridge, kNN, Random Forest, LightGBM, XGBoost,
MLP (PyTorch). Target scaled by the city's train-split max power. nRMSE = RMSE / train-split max power.
All numbers are test-set mean ± std over seeds 0/1/2.

**Same-city (chronological 80/20).** `static` uses the 21 inputs (engineered). `+lag` adds Output Power
at t-1 and t-2 from the same day; those rows exclude each day's first 2 samples.

| City | best static | nRMSE | best static+lag | nRMSE | GHI-linear baseline |
|---|---|---|---|---|---|
| Davis 6y | LightGBM 14.96 ± 0.00 | 5.7 % | XGBoost 12.12 ± 0.04 | 4.6 % | 17.19 |
| Amherst 3y | Random Forest 20.08 ± 0.02 | 15.2 % | Random Forest 15.65 ± 0.02 | 11.9 % | 22.54 |
| Huron 6y | LightGBM 3.81 ± 0.01 | 4.9 % | LightGBM 3.23 ± 0.00 | 4.2 % | 5.80 |
| La Jolla 6y | Random Forest 5.41 ± 0.01 | 7.5 % | Random Forest 4.22 ± 0.00 | 5.8 % | 6.95 |
| Santa Barbara 6y | LightGBM 8.99 ± 0.08 | 11.7 % | Random Forest 3.64 ± 0.01 | 4.7 % | 11.84 |

Gradient-boosted trees and Random Forest win everywhere. The MLP is within 1–13 % of the best, but it is the
best static model for none of the cities.

**Why Santa Barbara and Amherst are hard.** Satellite GHI tracks measured power much less closely there:
corr(P, GHI) is 0.75 in Santa Barbara and 0.80 in Amherst, against 0.97 in Davis. In Amherst, 17 % of
satellite-"clear" rows (k > 0.9) produce < 40 % of capacity. The scatter plot shows a column of true 0 kW
points predicted at ~90–100 kW, which looks like outages or snow on the panels. Clear-sky
output per W/m² is stable from year to year in every city, so this is not array degradation. It is a gap
between the satellite estimate and the local sky. Lagged power fills that gap: Santa Barbara falls from
11.7 % to 4.7 % nRMSE.

**3-year vs 6-year history** (identical test rows: 2016-05-26 .. 2016-12-31; 3y trains on 2014→, 6y on 2011→).

| City | LightGBM 3y → 6y | XGBoost 3y → 6y | MLP 3y → 6y | Ridge 3y → 6y |
|---|---|---|---|---|
| Davis | 11.74 → 11.62 | 11.80 → 11.65 | 12.87 → 11.87 | 13.13 → 13.89 |
| Huron | 3.12 → 3.06 | 3.22 → 3.15 | 3.14 → 3.23 | 3.47 → 3.66 |
| La Jolla | 5.54 → 5.48 | 5.51 → 5.49 | 5.55 → 5.55 | 6.28 → 6.29 |
| Santa Barbara | 8.61 → 9.92 | 8.51 → 10.09 | 9.28 → 10.80 | 8.81 → 9.65 |

More history helps flexible models slightly (1–2 %). The MLP gains the most (−8 % in Davis), which
matches the learning curve. It does not help the linear model, and it hurts in Santa Barbara, where
older years seem to follow a different power-vs-satellite relationship.

**Learning curve** (`figures/p2_learning_curve.png`, Davis). Ridge saturates at ~2k samples. LightGBM
overtakes it from ~4k samples. The MLP needs ~4k samples to stop being much worse and keeps improving to
the full 19k.

**Cross-city zero-shot** (train on Davis 6y; test on each target's test split; per-city input
standardization; target as a fraction of capacity).

| Target | best zero-shot | nRMSE | same-city best (static) | nRMSE |
|---|---|---|---|---|
| Huron | Random Forest 6.99 | 9.1 % | 3.81 | 4.9 % |
| La Jolla | Ridge 8.60 / GHI-linear 8.61 | 11.9 % | 5.41 | 7.5 % |
| Santa Barbara | kNN 11.72 | 15.3 % | 8.99 | 11.7 % |
| Amherst | LightGBM 28.30 | 21.4 % | 20.08 | 15.2 % |

Zero-shot error is 1.3–1.9× the same-city error. The GHI-only linear model is nearly as good as anything
else across cities. Complex models mostly learn Davis-specific mappings (its climate, albedo, array
response), and these do not transfer. That motivates Problem 5.

**Sequence variant: 30-min-ahead forecast** (window K = 12 past steps of all features + power; known-ahead
clear-sky irradiance, zenith and time at t+1; only intraday targets).
"+resid" means the model learns the correction to smart persistence P(t)·CS-GHI(t+1)/CS-GHI(t).

| Model | Davis RMSE | nRMSE | Amherst RMSE | nRMSE |
|---|---|---|---|---|
| Persistence | 17.84 | 6.79 % | 19.02 | 14.41 % |
| Smart persistence | 14.76 | 5.61 % | 18.42 | 13.95 % |
| Ridge (+resid) | 14.59 | 5.55 % | 14.57 | 11.04 % |
| **LightGBM** (+resid / direct) | **14.48 ± 0.02** | **5.51 %** | **13.92 ± 0.01** (direct) | **10.54 %** |
| LSTM direct → +resid | 19.30 → 15.36 | 7.34 → 5.84 % | 15.74 → 14.28 | 11.92 → 10.81 % |
| GRU direct → +resid | 18.25 → 15.42 | 6.94 → 5.87 % | 15.55 → 14.18 | 11.78 → 10.75 % |
| TCN direct → +resid | 20.76 → 14.82 | 7.90 → 5.64 % | 15.61 → 16.14 | 11.83 → 12.23 % |
| Transformer direct → +resid | 19.13 → 15.32 | 7.28 → 5.83 % | 16.52 → 15.75 | 12.52 → 11.93 % |

- **Davis:** sunny, so smart persistence is already strong, and the best model improves on it by only
  2 %. The remaining errors are sudden cloud arrivals that past data cannot predict.
- **Amherst:** variable weather, so models beat smart persistence by 24 %.
- **Deep models:** trained directly they do worse than persistence in Davis. Residual learning is
  essential for them, cutting their RMSE by up to 29 %. LightGBM on the flattened window is still best
  at this data size.

## Problem 3 — Dimension reduction → classification / regression
Reducers: PCA, Kernel PCA (RBF, γ = 1/n_features, fit on a 3,000-row train subsample), Autoencoder,
and β-VAE (PyTorch, 64-32-d encoder, mirrored decoder, β = 0.01). They are fit on the train split with
labels never seen. Downstream models: sky classifier (strict features, 29 dims) and Output-Power regressor
(static + lag features, 36 dims), each LogReg/Ridge and LightGBM. Cities: Davis 6y, Amherst 3y; seeds 0/1/2.

**Choice of d.** The PCA explained-variance curve (`figures/p3_variance_reconstruction.png`) has only a
weak elbow at d ≈ 3–4, then rises almost linearly. 90 % of the variance needs d = 15. The 13 one-hot
cloud-type columns cause this: after standardization each sparse column carries a similar, nearly
independent share of variance. d = 2/5/10 are the spec values, and d = 15 is the justified "90 % variance" choice.

**Intrinsic quality** (Davis, regression features; test reconstruction MSE in standardized units,
PCA/KPCA explained-variance ratio):

| d | PCA MSE / EVR | Kernel PCA MSE / EVR | AE MSE | VAE MSE |
|---|---|---|---|---|
| 2 | 0.867 / 0.40 | 0.951 / 0.23 | 0.237 | 0.225 |
| 5 | 0.718 / 0.59 | 0.857 / 0.37 | 0.113 | 0.107 |
| 10 | 0.448 / 0.76 | 0.716 / 0.48 | 0.033 | 0.031 |
| 15 | 0.092 / 0.90 | 0.527 / 0.56 | 0.015 | 0.014 |

The nonlinear autoencoders reconstruct 4–14× better than PCA at the same d. Kernel PCA is worst: its
pre-image approximation is learned from only 3,000 rows.

**Downstream: LightGBM, reduced vs raw** (test mean over 3 seeds; full grid incl. LogReg/Ridge in
`results/p3_downstream.csv`).

| Task | raw | best d = 2 | best d = 5 | best d = 10 | best d = 15 |
|---|---|---|---|---|---|
| Davis sky (bal. acc) | **0.762** | 0.688 AE | 0.704 VAE | 0.733 PCA | 0.736 PCA |
| Amherst sky (bal. acc) | 0.795 | 0.751 VAE | 0.794 VAE | 0.802 VAE | **0.806** PCA/VAE/KPCA |
| Davis power (RMSE kW) | **12.17** | 18.94 PCA | 15.39 PCA | 14.69 PCA | 14.50 PCA |
| Amherst power (RMSE kW) | **16.42** | 20.92 PCA | 19.26 PCA | 17.99 VAE | 17.61 VAE |

**Findings.**
- Compression hurts regression in every case. The raw model is 19 % (Davis) and 7 % (Amherst) better
  than the best reduced one. Unsupervised reducers spread the variance budget over all inputs, but
  Output Power depends mainly on two or three of them (GHI, lagged power). When those are mixed into
  components with 30+ weakly relevant dimensions, the tree model loses its sharp splits.
- For classification, compression is nearly free at d ≥ 10 and helps slightly in Amherst
  (0.806 vs 0.795 at d = 15). Removing redundant, noisy inputs acts as regularization on the smaller
  3-year training set.
- At small d (2–5), AE and VAE beat PCA and KPCA downstream by up to 0.21 balanced accuracy
  (Amherst, d = 2). At d ≥ 10 PCA catches up or wins. Better reconstruction does not mean better
  downstream features. In Davis the AE reconstructs 6× better than PCA at d = 15 (0.015 vs 0.092), yet its
  regression RMSE is no better.
- Linear downstream models suffer most from nonlinear codes. Ridge on a 2-dim AE code gives 78 kW
  RMSE, because the code is curved and a linear read-out cannot undo it.

**Visualization** (`figures/p3_tsne_umap.png`). t-SNE and UMAP of 3,000 test rows have trustworthiness
0.99–0.997, so the 2-D maps preserve local neighbourhoods well. The maps split into discrete islands,
one per cloud-type code (the one-hot columns dominate distances). Clear-sky / High-power rows form the
large connected regions. Overcast and Partly-cloudy rows mix within the same islands, the same confusion
seen in Problem 1.

## Problem 4 — Semi-supervised learning
Two base tasks, chronological 80/20, Davis 6y and Amherst 3y:
- **Regression:** Output Power from static features (no power lags, since lags are labels). Metric: nRMSE.
- **Classification:** sky condition, strict features. Metric: macro-F1.

For each seed, a random p ∈ {5, 10, 30, 50} % of the train rows keep their labels; the rest are used
unlabeled. 10/30/50 % come from the spec, and 5 % is added to probe the low-label end. Testing is on the
full test split.

| SSL method | idea | compared with (same labels) |
|---|---|---|
| Self-training LightGBM | reg: 3 rounds, a 5-model bagged LightGBM pseudo-labels the 20 % most confident (lowest ensemble std) unlabeled rows each round. clf: pseudo-labels rows with p ≥ 0.9 | LightGBM |
| Label spreading (clf) | kNN graph (k = 10) over labeled + unlabeled rows | LogReg |
| Mean Teacher MLP | supervised loss + consistency to an EMA teacher on noise-perturbed unlabeled rows | MLP |
| AE-pretrain MLP | denoising autoencoder pretrained on all train inputs, encoder fine-tuned on labeled rows | MLP |

**Label-efficiency results** (`figures/p4_label_efficiency.png`; mean over 3 seeds):

| Setting | metric | sup. LightGBM 10 % | Self-training 10 % | gain @10 % | sup. LightGBM 50 % | Self-training 50 % |
|---|---|---|---|---|---|---|
| Davis power | nRMSE | 6.15 % | 6.15 % | 0.00 ± 0.04 | 5.84 % | 5.82 % |
| Amherst power | nRMSE | 16.57 % | **16.14 %** | **+0.43 ± 0.09** | 15.67 % | 15.69 % |
| Davis sky | macro-F1 | 72.39 | **73.23** | **+0.84 ± 0.65** | 73.15 | 73.38 |
| Amherst sky | macro-F1 | 78.33 | **79.54** | **+1.21 ± 0.43** | 79.48 | 80.05 |

Gains (`p4_gains.csv`) are paired per seed, with positive = SSL better. At 10 % labels, self-training
beats its supervised baseline in 3 of 4 settings and ties in the 4th. The gain shrinks as labels grow
and is ~0 at 50 %. It also has the highest AUC of the label-efficiency curve (10–50 %) in 3 of 4
settings (`p4_auc.csv`): Davis power 0.9404, Amherst power 0.8419, Davis sky 0.7331.

**Why the gains are small, and the failure modes.**
- Labels are not the bottleneck. 10 % of Davis is still ~1,900 rows, enough for a 30-feature LightGBM
  to reach 6.15 % nRMSE vs 5.69 % with 100 % of labels (Problem 2). There is little room for unlabeled
  data to add information. The largest relative gains are on the smaller Amherst set and at 5 %
  (Amherst sky +1.63).
- Label spreading hurts everywhere (−1 to −6 F1). Its cluster/smoothness assumption fails: Problem 3's
  t-SNE shows Overcast and Partly-cloudy rows mixed inside the same cloud-type islands, so propagating
  labels along the kNN graph spreads the majority label across class boundaries.
- Mean Teacher and AE pretraining give mixed results, ±1 point. AE pretraining is unstable with few
  labels: Davis power at 5–10 % reaches 0.20–0.23 nRMSE for seed 2 vs 0.06–0.10 for seeds 0/1, because
  fine-tuning collapses from a poor starting point. That explains its large std.
- Self-training is the one method that helps consistently. Its base learner (LightGBM) is already the
  strongest model, and it only adopts pseudo-labels it is confident about. These likely come from the
  same weather regimes as the labeled rows, so they add more examples without much label noise.

## Problem 5 — Transfer learning (Davis 6y → data-poor 3y cities)
- **Source:** Davis 6y train split (~19k rows).
- **Targets:** Amherst 3y (main) and Huron, Santa Barbara, La Jolla 3y.
- **Task:** Output Power regression, static features.
- **Target protocol:** chronological 80/20. The test split is never used for fitting. Few-shot labels
  are k random rows of the target train split, k ∈ {10, 50, 100, 500}, with "all" as an upper reference.
- **Normalization:** per city, as in Problem 2. Inputs are standardized with each city's own unlabeled
  train inputs; target = P / capacity proxy (target train-split max).
- **Seeds:** 0/1/2 control both the k-sample draw and the models.

Baselines:
- **Zero-shot:** the source LightGBM or MLP applied directly.
- **Few-shot:** Ridge, LightGBM or MLP trained only on the k target labels. The best of the three is
  the baseline.

Transfer methods:
- **Linear recalibration:** a·f_src + b.
- **Residual stacking:** Ridge on [f_src, x].
- **Fine-tune MLP:** head only, or all layers.
- **LightGBM warm-start:** continue boosting the source model on target rows.
- **Pooled + upweighted:** source + target rows, with the target carrying 30 % of the weight.
- **CORAL + pooled:** source covariance aligned to the target's unlabeled inputs first.

**Target-domain RMSE (kW), Davis 6y → Amherst 3y** (mean ± std over 3 seeds; `results/p5_table.csv`
has all targets):

| k | Zero-shot (best) | Few-shot (best) | Transfer (best) | gain vs few-shot | gain vs zero-shot |
|---|---|---|---|---|---|
| 10 | 28.30 (LightGBM) | 29.78 (LightGBM) | **26.99 ± 2.16** LightGBM warm-start | +2.78 | +1.31 |
| 50 | 28.30 | 25.59 (LightGBM) | **22.43 ± 0.47** Linear recalibration | +3.16 | +5.87 |
| 100 | 28.30 | 23.76 (MLP) | **21.89 ± 0.17** Fine-tune MLP (head) | +1.86 | +6.41 |
| 500 | 28.30 | 21.71 (MLP) | **21.01 ± 0.17** Fine-tune MLP (all) | +0.70 | +7.30 |
| all (9.6k) | 28.30 | 20.56 (LightGBM) | **20.38 ± 0.07** CORAL + pooled | +0.18 | +7.92 |

**All targets, best transfer vs both baselines** (RMSE kW; gain = baseline − transfer, positive = transfer better):

| Target | k = 10 | k = 50 | k = 100 | k = 500 |
|---|---|---|---|---|
| Huron | 5.50 (+1.67 / +1.41) | 4.24 (+0.47 / +2.66) | 3.83 (+0.22 / +3.08) | 3.48 (+0.10 / +3.43) |
| Santa Barbara | 10.48 (+1.06 / +1.46) | 9.54 (+1.69 / +2.40) | 9.11 (+0.96 / +2.83) | 8.44 (+0.59 / +3.50) |
| La Jolla | 8.01 (+3.17 / +0.86) | 6.88 (+0.48 / +1.99) | 6.47 (+0.38 / +2.40) | 5.80 (+0.38 / +3.07) |

The gains are listed as (vs few-shot / vs zero-shot). Transfer beats both baselines in all 16 few-shot
settings and in 3 of 4 "all"-label settings; Huron with all labels is a tie (−0.002 kW). Its value is
largest at k = 10–100 and shrinks as target labels grow. At k = 10 the seed std is large (±1–2 kW), so
the k = 10 gains are within noise. From k = 50 on, the gain over the best baseline exceeds 2 std of
the transfer result everywhere except La Jolla at k = 50 and 100.

**What transferred and what did not.**
- **What transferred:** the shape of the irradiance → power response. With only 50 Amherst labels,
  linear recalibration (two parameters: a·f_src + b) cuts RMSE from 28.3 to 22.4 kW. The Davis model
  already ranks conditions correctly; it was mainly mis-scaled and offset for Amherst.
- **What did not transfer:** site-specific effects. Examples are Amherst's snow/outage zeros and the
  satellite-vs-local mismatch at Santa Barbara (Problem 2). The source has never seen these, so even
  the best transfer model in Amherst stays at ~16 % nRMSE.
- **The best methods let the target overrule the source gradually.** LightGBM warm-start is the best
  transfer method in 10 of 20 settings, and fine-tuning all MLP layers in 4. Warm-start keeps the source
  trees and adds small corrective trees. Pooled training with upweighting is more rigid and helps less
  at small k.
- **CORAL adds little over plain pooling:** 0.1–0.5 kW for Amherst, within ±0.1 kW for the others
  (−0.3 kW for Santa Barbara with all labels). Per-city standardization already aligns the first moments,
  and the remaining covariance shift is small next to the change in the label relationship.
- **Negative transfer was not observed** for the best method. Some individual methods do transfer
  negatively. Residual stacking in Santa Barbara at k = 50 (13.6 kW) is worse than zero-shot (11.9), and
  the head-only and linear fine-tunes plateau at or above few-shot once k ≥ 500 (`figures/p5_rmse_vs_k.png`).

## AI assistance disclosure
Code was written with Claude (Anthropic) as a coding assistant; all runs were executed and verified by the author.
