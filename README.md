# Corporate Financial Distress Prediction
## The Incremental Value of Market-Based Risk Indicators

**Status:** Research in Progress  
**Research Period:** October 2026  
**Target Deliverable:** Reproducible Empirical Analysis & Working Paper  
**Researcher:** Hyemin Park

---

## 1. Project Overview

This project investigates whether market-based risk indicators provide
incremental predictive value beyond accounting fundamentals in forecasting
corporate bankruptcy.

Financial statements provide information about a firm's profitability,
liquidity, leverage, and financial condition. However, accounting information
is released periodically and may not immediately reflect changes in market
expectations.

Market-based indicators, including stock returns, equity volatility, and
market capitalization, may capture additional information about a firm's
financial condition.

This study evaluates whether combining accounting and market information
improves bankruptcy prediction and whether Merton's Distance to Default
provides predictive information beyond conventional market indicators.

The primary objective is not simply to maximize prediction accuracy,
but to evaluate the incremental information content of different
financial risk indicators.

---

## 2. Research Questions

**RQ1.**
Do market-based indicators improve corporate bankruptcy prediction
beyond accounting fundamentals?

**RQ2.**
Does Merton's Distance to Default provide additional predictive
information beyond conventional accounting and market indicators?

**RQ3.**
Do these improvements persist under point-in-time data constraints
and out-of-sample evaluation?

---

## 3. Research Hypotheses

### H1: Incremental Value of Market Information

Market-based indicators provide incremental predictive value beyond
accounting fundamentals in forecasting corporate bankruptcy.

### H2: Incremental Value of Merton Distance to Default

Merton's Distance to Default provides additional predictive information
beyond conventional accounting and market indicators.

### H3: Robustness Under Realistic Information Constraints

Any incremental predictive improvements should be evaluated using
only information publicly available at each prediction date.

H3 is treated as a robustness and evaluation requirement rather than
an assumption that performance improvements must occur.

All hypotheses are subject to empirical testing.

---

## 4. Research Framework

The study compares three primary information sets.

| Model | Information Set | Purpose |
|-------|-----------------|---------|
| A | Accounting Fundamentals | Establish accounting-based baseline |
| B | Accounting + Market Indicators | Measure incremental value of market information |
| C | Accounting + Market Indicators + Merton DD | Measure incremental value of structural credit risk |

The comparisons are:

**Model B vs. Model A**

Measures the incremental predictive value of conventional market indicators.

**Model C vs. Model B**

Measures the incremental predictive value of Merton Distance to Default
after accounting for conventional market indicators.

To isolate information-set effects, models should initially be compared
using the same estimation method and the same eligible observations.

Machine-learning comparisons will be conducted separately.

---

## 5. Prediction Target

### Target Variable

The primary target is whether a company files for bankruptcy
within 12 months after a specified prediction date.

For firm i at prediction date t:

Y(i,t) = 1

if the firm files for bankruptcy during the following 12 months.

Otherwise:

Y(i,t) = 0

only when the firm has sufficient follow-up information to establish
that no qualifying bankruptcy occurred during the prediction window.

### Important Considerations

- The event definition must be consistent across firms.
- Prediction dates must precede bankruptcy filings.
- Firms without sufficient follow-up cannot automatically be labeled 0.
- Missing bankruptcy records must not automatically be interpreted
  as evidence of nonbankruptcy.
- Repeated observations from the same firm require appropriate
  treatment during evaluation.

The exact sample period and prediction frequency will be finalized
after assessing data availability.

---

## 6. Data Sources

### 6.1 Bankruptcy Events

**LoPucki Bankruptcy Research Database**

Used to identify bankruptcy events involving large public companies.

Initial exploration identified:

- 1,218 bankruptcy event records
- 992 records with available CIK identifiers
- 276 records with CIK identifiers during 2012–2022

These are preliminary counts from the currently explored dataset,
not the final modeling sample.

**Limitation:**

The LoPucki database does not cover every bankruptcy involving
a publicly traded company.

Consequently, absence from the database cannot independently
establish nonbankruptcy status.

A defensible event-labeling strategy and control sample are required
before model estimation.

### 6.2 Accounting Data

**SEC EDGAR CompanyFacts API**

Financial statement information will be collected from SEC filings.

Potential accounting variables include:

- Total Assets
- Total Liabilities
- Current Assets
- Current Liabilities
- Revenue
- Net Income
- Operating Cash Flow
- Cash and Cash Equivalents
- Shareholders' Equity

Derived variables may include:

- Leverage Ratio
- Current Ratio
- Return on Assets
- Profitability Measures
- Operating Cash Flow / Total Assets
- Asset Growth

Variable definitions will be documented and checked for consistency.

### 6.3 Market Data

Required market information may include:

- Historical Stock Prices
- Stock Returns
- Equity Return Volatility
- Market Capitalization
- Shares Outstanding

Potential sources include CRSP through WRDS or other historical
market-data providers with adequate coverage.

Market-data access and coverage have not yet been confirmed.

Particular attention will be given to delisted firms and the risk
of survivorship bias.

---

## 7. Point-in-Time Data Construction

A central requirement is that every prediction uses only information
available at the prediction date.

SEC CompanyFacts records contain fields including:

- `end`: Financial reporting period end
- `filed`: Date the information was filed with the SEC
- `val`: Reported financial value
- `form`: SEC filing form

For example:

| Financial Period End | Filing Date | Prediction Date | Available? |
|----------------------|-------------|-----------------|------------|
| 2011-12-31 | 2012-03-12 | 2012-04-30 | Yes |
| 2012-03-31 | 2012-05-15 | 2012-04-30 | No |

The second observation cannot be used for a prediction made
on April 30, 2012.

### Data Construction Rules

1. Define a prediction date.
2. Identify filings available on or before that date.
3. Select eligible accounting observations.
4. Resolve duplicate facts and reporting-period inconsistencies.
5. Calculate financial ratios.
6. Align historical market information with the prediction date.
7. Construct the forward-looking bankruptcy label.
8. Verify that no future information enters the predictors.

Filing amendments, reporting formats, and historical data coverage
will require additional validation.

---

## 8. Merton Structural Credit Risk Model

The Merton model interprets corporate equity as a contingent claim
on the value of the firm's assets.

Distance to Default is commonly expressed as:

DD = [ln(V / D) + (mu_A - 0.5 * sigma_A^2) * T]
     / [sigma_A * sqrt(T)]

Where:

- V: Estimated market value of firm assets
- D: Default threshold
- mu_A: Estimated expected asset return
- sigma_A: Estimated asset volatility
- T: Prediction horizon

Equity value and equity volatility are used to estimate
unobservable asset value and asset volatility.

### Implementation Requirements

- Estimate asset value using an explicitly documented method.
- Estimate asset volatility using observed equity information.
- Define and justify the default threshold.
- Specify the estimation window and prediction horizon.
- Avoid using arbitrary or simulated values as actual firm estimates.
- Distinguish structural default probabilities from observed
  bankruptcy frequencies.

The precise DD implementation will be selected after reviewing
the relevant literature and available market data.

---

## 9. Empirical Methodology

### 9.1 Baseline Models

The initial analysis will prioritize:

- Logistic Regression
- Accounting-based financial ratios
- Conventional market indicators

Additional models may include:

- XGBoost
- LightGBM

Complex models will be added only after the baseline data pipeline
and evaluation procedure have been validated.

### 9.2 Model Comparisons

The primary comparison is between information sets A, B, and C.

The same estimation approach should first be applied to all three
information sets.

A secondary analysis may compare statistical and machine-learning
methods using consistent input data.

### 9.3 Temporal Validation

Random splitting of firm-quarter observations can create
misleading evaluation results.

The study will prioritize chronological train/validation/test
partitions and assess potential overlap in forward-looking
label windows.

Additional precautions will address:

- Repeated observations from the same company
- Overlapping prediction horizons
- Data leakage
- Class imbalance
- Sample-selection bias
- Survivorship bias

### 9.4 Evaluation Metrics

Primary metrics:

- PR-AUC
- ROC-AUC

Additional evaluation:

- Precision
- Recall
- Confusion Matrix
- Brier Score
- Probability Calibration

Because bankruptcy is a relatively rare event, PR-AUC and
the number of false alarms are particularly important.

Performance differences should be assessed with appropriate
uncertainty estimates.

### 9.5 Model Interpretation

Where feasible, SHAP may be used to examine model predictions.

SHAP values describe contributions to model outputs.

They do not establish causal relationships between financial
variables and bankruptcy.

---

## 10. Expected Research Contributions

The project aims to:

1. Evaluate the incremental predictive value of market indicators
   beyond accounting fundamentals.

2. Examine whether Merton DD provides additional information
   beyond conventional market variables.

3. Develop a point-in-time financial dataset suitable for
   realistic bankruptcy prediction.

4. Compare predictive performance under consistent,
   out-of-sample evaluation procedures.

5. Establish a reproducible financial-data analysis framework
   that can support future corporate-event prediction research.

These are intended contributions, not completed findings.

The originality of the empirical contribution must be assessed
against existing literature.

---

## 11. Preliminary Data Exploration

Initial exploratory analysis has been conducted using
A123 Systems, a company that filed for bankruptcy in 2012.

### Total Assets

| Reporting Date | Total Assets (USD) |
|----------------|-------------------:|
| 2011-12-31 | 625,902,000 |
| 2012-03-31 | 513,661,000 |
| 2012-06-30 | 494,965,000 |

### Total Liabilities

| Reporting Date | Total Liabilities (USD) |
|----------------|------------------------:|
| 2011-12-31 | 329,537,000 |
| 2012-03-31 | 327,148,000 |
| 2012-06-30 | 388,000,000 |

### Preliminary Observation

The liabilities-to-assets ratio increased from approximately
52.6% to 78.4% across these reporting dates.

This suggests deterioration in the company's balance-sheet position.

However, a single bankrupt firm's financial history cannot establish
the predictive performance of any model.

The observations are exploratory and are not empirical evidence
supporting the research hypotheses.

---

## 12. Repository Structure

The intended repository organization is:

Project_02_Credit_Risk_Modeling/
│
├── README.md
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── notebooks/
│   ├── 01_Bankruptcy_Data_Exploration.ipynb
│   ├── 02_Bankruptcy_Data_Exploration.ipynb
│   ├── 03_Accounting_Data_Construction.ipynb
│   ├── 04_Market_Data_Construction.ipynb
│   ├── 05_Model_Comparison.ipynb
│   └── 06_Results_and_Interpretation.ipynb
│
├── src/
│   ├── data_collection.py
│   ├── feature_engineering.py
│   ├── merton_model.py
│   ├── modeling.py
│   └── evaluation.py
│
├── results/
│   ├── figures/
│   └── tables/
│
├── paper/
│   └── working_paper.md
│
└── requirements.txt

Note: This is the planned structure. Not all files exist yet.

---

## 13. Relationship to Project 03

**Project 03: Predicting IPO Likelihood of Private Companies**

Project 03 will investigate the probability that privately held
companies pursue or complete an IPO within a defined future period.

The projects share a methodological foundation:

- Financial statement analysis
- Firm-level panel data
- Feature engineering
- Point-in-time information alignment
- Event prediction
- Machine learning
- Probability calibration
- Model interpretation

However, the two projects have different prediction targets.

Project 02 focuses on corporate bankruptcy.

Project 03 focuses on IPO events among private companies.

The data-processing and evaluation framework may be reused,
but model parameters, target definitions, and validation procedures
must be developed for the new application.

---

## 14. Limitations

Potential limitations include:

- Incomplete bankruptcy-event coverage
- Selection bias in bankruptcy databases
- Difficulty constructing representative nonbankrupt controls
- Limited historical market-data access
- Missing or inconsistent SEC accounting tags
- Differences between default and legal bankruptcy
- Uncertainty in Merton model assumptions
- Survivorship and look-ahead bias
- Low bankruptcy-event frequency
- Limited generalizability across industries and periods

These limitations will be evaluated and reported explicitly.

---

## 15. Key References

Altman, E. I. (1968).
Financial Ratios, Discriminant Analysis and the Prediction
of Corporate Bankruptcy.
The Journal of Finance.

Merton, R. C. (1974).
On the Pricing of Corporate Debt:
The Risk Structure of Interest Rates.
The Journal of Finance.

Shumway, T. (2001).
Forecasting Bankruptcy More Accurately:
A Simple Hazard Model.
The Journal of Business.

Bharath, S. T., & Shumway, T. (2008).
Forecasting Default with the Merton Distance to Default Model.
The Review of Financial Studies.

Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008).
In Search of Distress Risk.
The Journal of Finance.

---

## 16. Research Status

**Current Stage: Research Design and Data Exploration**

Completed:

- Preliminary exploration of the LoPucki bankruptcy database
- Initial SEC CompanyFacts API testing
- Exploratory financial statement analysis of A123 Systems
- Identification of filing-date alignment requirements
- Definition of primary research questions and hypotheses

Not yet completed:

- Final research sample construction
- Representative nonbankrupt control selection
- Historical market-data integration
- Merton DD estimation using validated inputs
- Out-of-sample model comparisons
- Final empirical findings
- Working-paper draft

No final research conclusions are claimed at this stage.
