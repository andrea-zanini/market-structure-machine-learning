---
geometry: margin=2.5cm
fontsize: 11pt
---

# Market Structure Machine Learning: Regime Detection on the S&P 500

## Technical Report

---

## 1. Objective

The objective of this project is to identify market regimes of the S&P 500 with an unsupervised model and to assess whether they are persistent and stable out of sample.

The analysis addresses three questions:

- How many hidden states does the data support when the choice is made on data not used for estimation?
- Do the recovered regimes keep the same economic profile on validation and on a final out-of-sample test?
- How persistent are the regimes?

---

## 2. Data

- **Series**: S&P 500 index (`^GSPC`), daily adjusted close from yfinance, 2016-11-21 to 2026-11-20 (2,514 days). The series is a price index without dividends
- **Returns**: daily log returns $r_t = \ln(P_t / P_{t-1})$
- **Split**: chronological, applied to the 2,388 dates for which all features exist

| Set | Period | Days |
|---|---|---|
| Train (60%) | 2017-05-24 to 2023-01-31 | 1,432 |
| Validation (20%) | 2023-02-01 to 2024-12-24 | 478 |
| Test (20%) | 2024-12-26 to 2026-11-20 | 478 |

The train set is used to estimate the PCA and the HMM, the validation set to choose the number of states, and the test set only once for the final out-of-sample evaluation.

---

## 3. Methodology

### 3.1 Features

Five features describe the state of the index on day $t$, using data up to $t$:

- **RSI (14)**: $\text{RSI}_t = 100 - \dfrac{100}{1 + RS_t}$, where $RS_t$ is the ratio of exponentially weighted average gains and losses of the price changes
- **Mean**: $\bar{r}_t = \dfrac{1}{21}\sum_{k=0}^{20} r_{t-k}$
- **Volatility**: sample standard deviation of $r$ over 21 days
- **Skewness**: sample skewness of $r$ over 126 days
- **Kurtosis**: sample excess kurtosis of $r$ over 126 days

### 3.2 Principal component analysis

Features are standardised with the **train** mean and standard deviation. The correlation matrix of the train features is eigen-decomposed, and eigenvectors with eigenvalue above the Marchenko-Pastur upper bound are kept:

$$\lambda_{max} = \left(1 + \sqrt{q}\right)^2, \qquad q = N/T$$

with $N = 5$ features and $T = 1{,}432$ days, so $\lambda_{max} = 1.12$. Validation and test data are projected with the train mean, standard deviation and loadings.

### 3.3 Hidden Markov Model

The hidden state $s_t \in \{1, \dots, K\}$ follows a first-order Markov chain with transition matrix $A = (a_{ij})$, $a_{ij} = P(s_t = j \mid s_{t-1} = i)$. The observed principal components $x_t$ are Gaussian with diagonal covariance given the state:

$$x_t \mid s_t = j \;\sim\; \mathcal{N}\left(\mu_j,\, \text{diag}(\sigma_j^2)\right)$$

Parameters are estimated by expectation-maximisation (Baum-Welch). Because the likelihood has local maxima, each model is fitted from 20 random starts and the one with the highest log-likelihood is kept.

The states used in the results are the **Viterbi path**, $\hat{s}_{1:T} = \arg\max P(s_{1:T} \mid x_{1:T})$, which uses the whole observation sequence and is therefore a retrospective classification. A real-time classification would use the filtered probabilities, obtained with Bayes' rule at each step:

$$P(s_t = j \mid x_{1:t}) \;\propto\; P(x_t \mid s_t = j) \sum_{i} P(s_{t-1} = i \mid x_{1:t-1})\, a_{ij}$$

### 3.4 Choice of the number of states

For $K = 2, \dots, 6$ we compute log-likelihood, AIC and BIC. The number of free parameters of a diagonal Gaussian HMM with $F$ features is

$$k = K^2 - 1 + 2KF$$

(initial probabilities, transition probabilities, means and variances), and

$$\text{AIC} = 2k - 2\ln L, \qquad \text{BIC} = k\ln T - 2\ln L$$

In addition we compute the share of days each state receives on the validation set.

---

## 4. Validation

- **Chronological split**: parameters are estimated on the train period only
- **No leakage in the projection**: PCA mean, standard deviation and loadings come from the train set
- **Number of states chosen on validation**, test used once
- **Same state labels on all splits**: states are not re-estimated on validation or test
- **Fixed random seeds** (0 to 19) so that estimation is deterministic

---

## 5. Results

### Model selection

| States | Train log-lik. | Train AIC | Train BIC | Val. log-lik. | Val. AIC | Val. BIC |
|---|---|---|---|---|---|---|
| 2 | -3976.7 | 7975.4 | 8033.4 | -1475.4 | 2972.7 | 3018.6 |
| 3 | -3440.8 | 6921.5 | 7026.9 | -1259.5 | 2559.0 | 2642.4 |
| 4 | -2909.8 | 5881.5 | 6044.8 | -1141.3 | 2344.5 | 2473.8 |
| 5 | -2736.9 | 5561.9 | 5793.6 | -1076.3 | 2240.6 | 2424.0 |
| 6 | -2532.2 | 5182.3 | 5493.1 | -1060.9 | 2239.7 | 2485.7 |

Share of validation days assigned to each state:

| States | State 0 | State 1 | State 2 | State 3 | State 4 | State 5 |
|---|---|---|---|---|---|---|
| 2 | 79.5% | 20.5% | | | | |
| 3 | 81.8% | 0.0% | 18.2% | | | |
| 4 | 32.6% | 67.4% | 0.0% | 0.0% | | |
| 5 | 0.0% | 27.6% | 72.4% | 0.0% | 0.0% | |
| 6 | 0.0% | 1.0% | 29.1% | 0.0% | 0.0% | 69.9% |

Information criteria improve monotonically on the train set and the validation likelihood keeps improving, but every model with three or more states has at least one state with no validation days. Two states are the largest model that is populated on every split.

### Regime profiles (S&P 500 log returns, annualised)

| Split | State | Mean | Volatility | Sharpe | Persistence | Share of days |
|---|---|---|---|---|---|---|
| Train | Bull | +32.9% | 12.3% | 2.30 | 0.981 | 65.8% |
| Train | Bear | -36.0% | 31.0% | -1.31 | 0.965 | 34.2% |
| Validation | Bull | +34.8% | 11.3% | 2.67 | 0.987 | 79.5% |
| Validation | Bear | -33.8% | 16.5% | -2.33 | 0.949 | 20.5% |
| Test | Bull | +26.2% | 11.9% | | | 70.7% |
| Test | Bear | -39.0% | 25.0% | | | 29.3% |

The Sharpe ratio uses a risk-free rate of 4.65%. Mean is the average daily log return times 252, volatility the daily standard deviation times $\sqrt{252}$. On the train and validation sets persistence is the staying probability of the transition matrix and its empirical counterpart respectively.

### Persistence

The estimated transition matrix is

$$A = \begin{pmatrix} 0.9814 & 0.0186 \\ 0.0347 & 0.9653 \end{pmatrix}$$

The expected duration of state $s$ is $1/(1 - a_{ss})$: about 54 days for Bull and 29 days for Bear.

---

## 6. Economic Interpretation

**Two meaningful regimes.** The Bull state combines positive returns and low volatility (11-12%); the Bear state combines negative returns with higher volatility (16-31%). The ordering and the size of the two profiles are stable from train to the final test, and the Bear state coincides with the main stress episodes of the sample (2018, 2020, 2022 and 2025).

**Persistence.** Regimes last weeks (expected 54 and 29 days), which is consistent with volatility clustering: calm and turbulent periods tend to follow themselves.

**Why more states do not help.** States beyond the second capture episodes of the train period that do not recur on validation, as shown by the empty states.

**The state-return link is partly mechanical.** Mean return and RSI are among the features, so a state defined on them will naturally show positive or negative same-period returns. The profiles describe the market state; they are not evidence that the state forecasts returns.

---

## 7. Limitations

- **One series**: a single index with about 2,400 daily observations and a limited number of stress episodes
- **Retrospective labels**: the states use the Viterbi path, so the label of a day depends on later observations. Any real-time use must rely on filtered probabilities
- **Gaussian emissions**: heavy tails and skewness are not modelled directly
- **Two-state simplification**: the choice relies on validation occupancy, not on information criteria, which favour more states
- **PCA on five variables**: the Marchenko-Pastur bound is close to 1 because $q = N/T$ is small, so the selection of components is close to a standard eigenvalue rule
- **Price index**: no dividends are included
- **Label assignment**: Bull and Bear are chosen by inspecting the train and validation profiles; state indices depend on the random starts (seeds fixed)

---

## 8. Conclusion

A Gaussian HMM on a PCA of five index features recovers two persistent regimes, Bull and Bear, that are stable on train, validation and an out-of-sample test. The number of states is chosen on data not used for estimation and the limits of the approach are stated.

Natural extensions are regime probabilities from Bayesian filtering for real-time use, regime-conditional risk measures (volatility, Value at Risk and Expected Shortfall), additional inputs such as breadth and cross-asset volatility, and a comparison with a Student-t emission model.
