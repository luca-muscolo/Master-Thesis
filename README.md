# Synthetic Data Augmentation for Volatility Forecasting

MSc thesis project (Erasmus University Rotterdam) studying whether **wavelet-based synthetic
financial data** can improve **realized-volatility forecasts**.

## Overview

Volatility-forecasting models benefit from more training data, but real financial history is
finite, non-stationary, and expensive to obtain. This project asks a simple question: *if we
generate realistic synthetic return series and add them to the real data, do volatility forecasts
get better?* The synthetic series are produced with a **scattering-spectra** generative model
(Morel et al., 2023), which matches the multi-scale statistics of real S&P 500 (SPY) daily log
returns instead of assuming a parametric model — so the generated paths reproduce the key
*stylized facts* of markets (fat tails, volatility clustering, the leverage effect). Four forecasting
models (HAR, ElasticNet, XGBoost, MLP) are then trained on **real-only** versus **real + synthetic**
data and compared on out-of-sample realized volatility across horizons from one week to ~100 trading
days, with a **Diebold–Mariano test** to check whether differences are statistically significant.

## Synthetic data generation

The generator matches wavelet scattering statistics of the real series rather than fitting a model,
so the synthetic paths look and behave like real markets (top = real SPY returns, below = generated):

![Real vs. generated daily log returns](plots/grad_desc_data.png)

Quality is validated against empirical stylized facts. For example, the generated series reproduce
the **heavy (power-law) tails** of real returns — generated tails (grey) track the real tail (red):

![Heavy-tail validation (CCDF)](plots/heavy_tails.png)

## Key finding

**Synthetic augmentation helps the linear models at short horizons, but not the nonlinear ones.**

- For **HAR** (and ElasticNet), adding synthetic data gives small but consistent RMSE reductions at
  the 1-week and 1-month horizons (generated-RMSE boxes sit *below* the red real-only line), with the
  benefit fading at longer horizons.
- For the **MLP** (and XGBoost), augmentation provides no reliable improvement — the boxes mostly
  straddle or sit above the real-only line and the variance increases.

| HAR (linear) — improves at short horizons | MLP (nonlinear) — little/no benefit |
|---|---|
| ![HAR results](plots/HAR_BP.png) | ![MLP results](plots/MLP_BP.png) |

*Each box shows the RMSE distribution over repeated runs at data-augmentation levels 1/5/10; the red
line is the real-data-only RMSE. Below the line = improvement.*

## What the code does

All scripts live in [`codes/`](codes/):

| File | Role |
|------|------|
| `WRDS_fetch_data_TC_LFM.py` | Pulls daily SPY returns from CRSP via WRDS and converts them to log returns. |
| `Data_Cleaning_TC_LFM.py` | Aligns the series to true NYSE trading days and checks for missing values. |
| `Weak_Self_Similarity_Check_TC_LFM.py` | Tests the series for (weak) self-similarity via wavelet power-spectrum and sparsity scaling — the property that motivates the scattering-spectra generator. |
| `Data_Generation_TC_LFM.py` | Generates the synthetic log-return series (and per-fold sets for cross-validation) with the scattering-spectra model. |
| `Synthetic_Data_Evaluation_TC_LFM.py` | Validates synthetic-data quality against real stylized facts: heavy tails, volatility clustering, leverage effect. |
| `models_volatility_TC_LFM.py` | The forecasting models — HAR, ElasticNet, XGBoost, MLP — with feature engineering, Optuna tuning, and time-series cross-validation. |
| `models_parameters_TC_LFM.py` | Helper to save and organize tuned hyperparameters and scores. |
| `Evaluation_DB_test_TC_LFM.py` | Diebold–Mariano test and bootstrap confidence intervals for RMSE improvements. |
| `main_TC_LFM.py` | Orchestrates the experiment: load data, train real vs. real+synthetic models per horizon and augmentation level, and evaluate. |
| `Results_Box_Plots_TC_LFM.py` | Aggregates the saved scores into the result box plots above. |

## Tech stack

Python · PyTorch · [`scatspectra`](https://github.com/RudyMorel/scattering_spectra) (Morel et al.) ·
XGBoost · scikit-learn · Optuna · statsmodels · powerlaw · WRDS/CRSP for the data.

## A note on the data

The raw data is **daily close-to-close returns for SPY (the S&P 500 ETF), 2000–2024**, retrieved from
**CRSP via [WRDS](https://wrds-www.wharton.upenn.edu/)**. WRDS is an institutional, license-restricted
data service, so the raw return files are **not included** in this repository and cannot be
redistributed. `WRDS_fetch_data_TC_LFM.py` shows exactly how the data was queried; with your own WRDS
credentials and the `directory` path set, the pipeline reproduces from scratch. The 2000–2020 window is
used for training/generation and 2021–2024 is held out as the test set.

## Author

Luca Francesco Muscolo — Erasmus University Rotterdam.
