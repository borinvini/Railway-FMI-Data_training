# Experiments log

Ideas tested on the numeric target (`differenceInMinutes`, the delay in minutes at the target station) and their outcomes. Each entry says what was tried, how it was measured, and the result. The code of experiments that did not help was removed; this file is the record.

## Common setup
- **Split:** the newest year (2025) is the hold-out. 2018–2024 are split 80/20 by operating day (train/test). Cancelled trains are dropped (`REGRESSION_CANCELLED_POLICY = 'drop'`).
- **Main metric:** hold-out `mae_skill` = 1 − MAE / MAE of always predicting the train median. Above 0 beats the median; about 0 means no skill.
- **Noise level:** about ±0.01 skill, which is the spread between feature scenarios in the grid.

## 1. Numeric scenario grid on Roihu (Nov 2026)
- **Models:** XGBoost, LightGBM, Random Forest and the ridge baseline.
- **Scale:** 13 feature scenarios (`config/scenarios.txt`) × 7 stations (HKI PSL TPE SK YV OL ROI).
- **Training:** RandomizedSearchCV up to 50 iterations, day-grouped CV, `reg:absoluteerror` on the raw minutes.
- **Result:** XGBoost hold-out skill is between −0.04 and +0.04 in every cell (OL +0.026 to +0.041, SK −0.005 to +0.032). R² is about 0. Adding weather columns (rolling windows, weather scenarios, up to 131 features) never helps.
- **Results:** `Railway-FMI-Data-CSV-Files-v2/AI Results/NUMERIC/` (`numeric_grid_all_stations.csv`).

## 2. Feature engineering with real-time information (27–30 Nov 2026, local)
**Model:** XGBoost with the grid's OL scenario-10 parameters, one fit with no search, scored on the 2025 hold-out.

**Feature groups added one at a time at OL** (hold-out skill):

| Step | Features added | Skill |
|---|---|---|
| Baseline | Grid features | +0.04 |
| Day-ahead | Train identity, timetable-slot history, holidays, weather along the upstream route, median loss | no gain (≤ +0.04) |
| Real time | Delay at origin departure | +0.08 |
| Real time | Network state 60 min before arrival | +0.10 |
| Real time | Own delay ≥ 30 min before arrival | +0.33 |
| Real time | Delay at the previous stop (nowcast) | +0.56 |
| Ablation | Same, with all weather removed | unchanged |

**At all 7 stations:** the baseline is about 0, 30 min ahead gives +0.25 to +0.41, and the nowcast gives +0.43 to +0.69.

**FCLL-Net as a regressor at OL** (L1 loss, H = Z = 5):
- Nowcast skill +0.72, against +0.67 for XGBoost on the same trains.
- 30 min ahead skill +0.47, against +0.40 for XGBoost. Removing the weather changed nothing.

**Day-ahead classifier for ≥ 15 min late** (XGBoost, 5 seeds + day bootstrap): weather adds PR-AUC +0.019 (95% CI 0.002–0.035). This is a small but real lift.

**Conclusion:** the skill comes from real-time delay information, not from weather.

## 3. PCA and PCA-like weather features (22 Dec 2026, local)
**Question:** can a compact projection of the 131 scenario-13 features (7 operational, 124 weather) give XGBoost a cleaner signal?

**Setup:**
- **Stations:** OL and SK.
- **Model:** XGBoost, RandomizedSearchCV (`--search-iterations 20`, best of n_iter 10 and 20), day-grouped CV, `reg:absoluteerror`.
- **Fitting:** the projection is fitted after stage 505 on train rows only (StandardScaler, then the method), and applied unchanged to test and hold-out.
- **Modes:** "replace" drops the projected inputs; "augment" keeps them and adds the components.

**Hold-out skill and its difference from the best baseline (B1).** Hold-out MAE of always predicting the median: OL 5.81 min, SK 4.20 min.

| ID | Variant | Features | OL skill | OL Δ | SK skill | SK Δ |
|---|---|---|---|---|---|---|
| B0 | Scenario 13 raw | 131 | +0.027 | −0.008 | +0.019 | −0.013 |
| **B1** | **Scenario 2 raw (operational + instant weather)** | 19 | **+0.035** | 0 | **+0.032** | 0 |
| P1 | PCA of all features, 95% variance | 60 | −0.002 | −0.036 | −0.002 | −0.034 |
| P2 | PCA of all features, 10 components (59% variance) | 10 | −0.003 | −0.038 | −0.002 | −0.034 |
| P3 | Weather PCA 95% (55 components) + raw operational | 62 | +0.035 | +0.001 | +0.027 | −0.005 |
| P4 | Weather PCA, 10 components (61% variance) + raw operational | 17 | +0.038 | +0.004 | +0.030 | −0.002 |
| P5 | PCA per family (instant / 12h / 24h / 72h / scenario flags), 90% each | 69 | +0.026 | −0.009 | +0.021 | −0.011 |
| P6 | PCA per weather variable (value + its windows), 2 each | 67 | +0.020 | −0.015 | +0.022 | −0.009 |
| P7 | Raw scenario 13 + 10 weather PCs (augment) | 141 | +0.021 | −0.013 | +0.012 | −0.020 |
| K1 | Kernel PCA (RBF, Nystroem 1000) of weather, 10 + raw operational | 17 | +0.038 | +0.003 | +0.031 | −0.001 |
| K2 | Factor analysis of weather, 10 + raw operational | 17 | +0.017 | −0.017 | +0.025 | −0.006 |
| K3 | FastICA of weather, 10 + raw operational | 17 | +0.019 | −0.016 | +0.019 | −0.012 |
| K4 | PLS (supervised) of weather, 10 + raw operational | 17 | +0.031 | −0.003 | +0.032 | +0.001 |

Test-set skill moved the same way: +0.07 to +0.09 for every hybrid, against about +0.005 for P1 and P2.

**Conclusion: no gain.**
- No variant beats B1 by +0.01 at both stations.
- The best (P4, K1, K4) only tie it, with 17 features instead of 19.
- Projecting the operational columns removes all the skill (P1, P2).
- More weather information, raw or projected, makes the result slightly worse.
- The implementation was removed. Raw results stay in `results/projection/` (local, not in git).
