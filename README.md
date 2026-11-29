# Market Structure Machine Learning: Regime Detection on the S&P 500

## Overview

This project identifies market regimes of the S&P 500 index with a Gaussian Hidden Markov Model (HMM) applied to a low-dimensional representation of the index's own behaviour.

The project covers:
- Feature construction from index prices (RSI, rolling mean, volatility, skewness, kurtosis)
- Dimensionality reduction with PCA, keeping components above the Marchenko-Pastur bound
- Gaussian HMM estimation with multiple random starts
- Choice of the number of states with a chronological train / validation / test split
- Regime profiles, persistence and an out-of-sample test

---

## Key Idea

The central question is:

> Can an unsupervised model recover meaningful, persistent and out-of-sample stable market regimes from the index alone?

The answer found here is yes: two regimes, **Bull** (positive returns, low volatility) and **Bear** (negative returns, higher volatility), are recovered with a consistent profile on train, validation and test.

---

## Methodology

**Data**
- S&P 500 index (`^GSPC`), daily adjusted close via yfinance: 2016-11-21 to 2026-11-20 (2,514 days), log returns
- Chronological split of the 2,388 feature dates: 60% train (2017-05-24 to 2023-01-31), 20% validation (2023-02-01 to 2024-12-24), 20% test (2024-12-26 to 2026-11-20)

**Features**
- RSI (14 days), mean log return (21 days), volatility (21 days), skewness (126 days), excess kurtosis (126 days)

**Dimensionality reduction**
- Features standardised with train mean and standard deviation, PCA on the train correlation matrix
- Components kept when the eigenvalue exceeds the Marchenko-Pastur bound $(1 + \sqrt{N/T})^2$: two components, explaining about 75% of the variance
- Validation and test are projected with train parameters only

**Hidden Markov Model**
- Gaussian emissions with diagonal covariance, estimated with EM (hmmlearn), 20 random starts per model, best log-likelihood kept
- Candidate numbers of states: 2 to 6
- Selection: log-likelihood, AIC and BIC on train and validation, and the share of days each state receives on the validation set

**Choice of two states**
- On the train set, log-likelihood, AIC and BIC keep improving up to 6 states, so information criteria alone do not select a model
- On the validation set, every model with three or more states leaves at least one state with zero days
- Two states are populated on every split and have stable profiles: this is the criterion used

---

## Results

State statistics are computed on the S&P 500 log returns of the days assigned to each state (annualised, risk-free rate 4.65%).

| Split | State | Mean (ann.) | Volatility (ann.) | Persistence | Share of days |
|---|---|---|---|---|---|
| Train | Bull | +32.9% | 12.3% | 0.981 | 65.8% |
| Train | Bear | -36.0% | 31.0% | 0.965 | 34.2% |
| Validation | Bull | +34.8% | 11.3% | 0.987 | 79.5% |
| Validation | Bear | -33.8% | 16.5% | 0.949 | 20.5% |
| Test | Bull | +26.2% | 11.9% | | 70.7% |
| Test | Bear | -39.0% | 25.0% | | 29.3% |

Persistence is the probability of staying in the same state from one day to the next. The expected duration is $1/(1 - p)$, about 54 days for Bull and 29 days for Bear.

**Key findings**
- Two regimes with an economically sensible profile are stable out of sample
- The Bear regime captures the main stress episodes of the sample (2018, 2020, 2022, 2025)
- Regimes are persistent: they last weeks, consistent with volatility clustering
- Models with more than two states are not supported: they leave empty states on the validation set

---

## Preview

![Market Regimes](data/plot/regime.png)

---

## Limitations

- **Single series**: one index, about 2,400 daily observations and a handful of stress episodes
- **Contemporaneous link by construction**: the features include trailing returns (mean and RSI), so the association between state and same-period return is partly mechanical. The predictive content of the regimes is not assessed here
- **Retrospective labels**: `predict` uses the whole observation sequence (Viterbi), so the state of a day uses information from later days. Real-time use requires filtered probabilities
- **Gaussian emissions**: heavy tails are not captured explicitly; extreme days may be absorbed by the Bear state
- **Two states** are a simplification of market structure; the choice relies on validation occupancy, not on information criteria
- **PCA on five features**: with $N = 5$ and $T$ about 1,400, the Marchenko-Pastur bound is close to 1, so the component selection is close to a standard eigenvalue rule
- **Price index**: `^GSPC` is a price index without dividends
- **State labels** (Bull / Bear) are assigned by inspecting the train and validation profiles; state indices depend on the random starts (seeds are fixed)

---

## Future Extensions

- Regime probabilities from the forward (Bayesian filtering) recursion, usable in real time, instead of the retrospective Viterbi labels
- Regime-conditional risk measures (volatility, Value at Risk, Expected Shortfall)
- Comparison with a Student-t emission model

---

## Tech Stack

- Python
- pandas, numpy, scipy
- hmmlearn (Gaussian HMM)
- matplotlib, seaborn
- yfinance (data)

---

## Structure

- `src/` → core modules (data, features, hidden_markov, plot, clean_data)
- `data/asset data` → saved snapshot of prices and returns used for the published results
- `data/feature` → train, validation and test principal components built from the snapshot
- `data/plot` → regime chart
- `main.py` → state selection, state profiles and regime chart
- `docs/technical_report.pdf` → detailed methodology

To reproduce the published numbers run `python main.py`: it uses the saved snapshot in `data/`. `src/clean_data.py` downloads fresh data from yfinance and overwrites the snapshot, so the sample and the results change with the download date.

---

## Takeaway

A Gaussian HMM on a PCA of a few index features recovers two persistent regimes, Bull and Bear, whose profile is stable from train to an out-of-sample test. Model selection is done on data not used for estimation, and the limits of the approach (single series, retrospective labels, partly mechanical link with returns) are stated explicitly.
