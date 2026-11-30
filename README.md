# SPY Time-Series Momentum & Market Regime Classifier

This repository contains a complete end-to-end Machine Learning pipeline applied to quantitative finance. It was built to demonstrate a deep, practical understanding of Module 1: Introduction to Machine Learning. 

Rather than building a "fake" model that looks perfect in a backtest, this project focuses heavily on **methodological rigor and honest evaluation**. It exposes the harsh reality of financial machine learning: the gap between in-sample perfection and out-of-sample failure.

##  The Core Problem
Can historical price momentum predict future returns of the SPY ETF? While many retail traders believe so, this project mathematically proves why linear models fail in highly efficient markets, and why high classification accuracy is often a deceptive illusion. 

##  Methodology & Strict Data Handling
- **No Data Leakage:** `StandardScaler` and `PolynomialFeatures` are always fitted **only** on the training set inside a Scikit-Learn `Pipeline`.
- **No Look-ahead Bias:** The data is split chronologically (70% Train, 30% Test). 
- **Target Overlap Prevention:** We implemented an **Embargo Gap** (`FORWARD_HORIZON = 5`) between the training and test sets to ensure the forward-looking target of the last training day does not leak into the test period.
- **Time-Series Cross-Validation:** We used `TimeSeriesSplit` instead of standard `KFold` to prevent the model from training on the future during hyperparameter tuning.

##  The 5-Stage Experiment

**Stage 1: Data & Financial EDA**
* Extracted SPY daily prices since 2000 using `yfinance`.
* Engineered momentum features (10, 25, 60, 120, 240-day lag returns).
* **EDA Insights:** Future returns exhibit extreme *fat tails* (Kurtosis = 6.7) and negative skewness. Features show severe *multicollinearity* (e.g., 60d and 120d momentum correlate at 0.70).

**Stage 2: The Bias-Variance Tradeoff**
* **Linear Regression:** Resulted in an out-of-sample R² of **-0.009**. The model underfits completely; there is no linear signal.
* **Polynomial Features:** Adding complexity (Degree 4) increased in-sample R² to 0.170 but caused a catastrophic collapse in out-of-sample R² to **-1.202**. This perfectly demonstrates the classic Overfitting trap.

**Stage 3: Regularization (Ridge, Lasso, Elastic Net)**
* Used `TimeSeriesSplit` CV to tune penalties.
* **Lasso (L1)** aggressively zeroed out 4 out of 5 features. However, the remaining weight was negligible. This proves that regularization stabilizes the model but cannot magically create alpha where none exists.
* **Elastic Net** provided the most balanced handling of the heavily correlated momentum features.

**Stage 4 & 5: The "Accuracy Trap" in Classification**
* Built a Logistic Regression model to predict the daily direction (Up/Down).
* **The Illusion:** The model achieved an accuracy of **60.65%**. 
* **The Reality:** The baseline of simply predicting "Up" every day is also 60.65% (since SPY has an upward drift). 
* **Diagnostics:** The Confusion Matrix showed zero Recall for the "Down" class. More importantly, the **ROC-AUC curve scored 0.4930** (worse than a random coin flip). The Long/Short trading strategy simply tracked Buy & Hold, offering zero downside protection.

## 📂 Repository Structure
```text
├── spy_momentum_regime_analysis.ipynb            # Complete analysis (Stages 1-5)
├── figures/               # Generated plots (EDA, Overfitting, ROC, etc.)
└── README.md              # Project documentation
