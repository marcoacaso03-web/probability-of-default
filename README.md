# 🎯 Probability of Default Model

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-quality **Probability of Default (PD) model** built on the
[German Credit Dataset](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))
from the UCI Machine Learning Repository.

Estimates the probability that a bank customer will default on a loan using
**Logistic Regression** with **Platt scaling calibration** and **SHAP explainability**.

---

## Project Overview

| | |
|---|---|
| **Objective** | Estimate per-customer probability of loan default |
| **Dataset** | German Credit — 1,000 samples, 20 features, binary label |
| **Model** | Logistic Regression + CalibratedClassifierCV (Platt) |
| **Explainability** | SHAP (global beeswarm + local waterfall) |
| **Target** | ``default``: 0 = good credit, 1 = bad credit |

---

## Project Structure

```
probability-of-default/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── data/
│   └── raw/
│       └── german_credit.csv          # Cached dataset
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py                  # Fetch from UCI, recode target
│   │   └── preprocessor.py            # Encoding, scaling, split
│   ├── models/
│   │   ├── __init__.py
│   │   ├── trainer.py                 # Pipeline build, train, save, load
│   │   └── evaluator.py               # AUC, KS, Gini, F1, plots
│   └── explainability/
│       ├── __init__.py
│       └── shap_explainer.py          # SHAP summary + waterfall
│
├── scripts/
│   ├── train.py                       # End-to-end training (CLI)
│   └── predict.py                     # Single-customer prediction (CLI)
│
├── tests/
│   ├── __init__.py
│   ├── test_loader.py
│   ├── test_preprocessor.py
│   └── test_evaluator.py
│
└── outputs/
    ├── models/
    │   └── pd_model.pkl               # Serialized model
    ├── plots/
    │   ├── roc_curve.png
    │   ├── confusion_matrix.png
    │   ├── shap_summary.png
    │   └── shap_waterfall.png
    └── reports/
        └── metrics.json
```

---

## Setup

```bash
git clone https://github.com/<username>/probability-of-default.git
cd probability-of-default

python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

---

## Usage

### Train the model

```bash
python scripts/train.py --test-size 0.2 --random-state 42 --output-dir outputs
```

This will:
1. Download the German Credit Dataset from UCI
2. Preprocess (encode categoricals, scale numericals)
3. Train Logistic Regression with class balancing
4. Calibrate probabilities via Platt scaling
5. Evaluate (ROC-AUC, KS, Gini, F1)
6. Generate SHAP summary + waterfall plots
7. Save model to `outputs/models/pd_model.pkl`

### Predict on a new customer

```bash
python scripts/predict.py '{"checking_status": "A11", "duration": 6, "credit_history": "A34", ...}'
```

Output:
```json
{
  "probability_of_default": 0.312,
  "risk_label": "MEDIUM",
  "threshold_used": 0.5
}
```

### Run tests

```bash
pytest tests/ -v
```

---

## Model & Methodology

### Logistic Regression

The model uses L2-regularized Logistic Regression as the base estimator.
It provides well-calibrated odds ratios and is highly interpretable —
key requirements in credit risk under Basel II/III regulations.

### Class Imbalance

The dataset has a 70/30 class imbalance (700 good / 300 bad).
Handled via ``class_weight='balanced'`` which inversely weights
samples by class frequency — no synthetic oversampling needed.

### Platt Scaling Calibration

Raw Logistic Regression probabilities can be poorly calibrated.
We apply **Platt scaling** (sigmoid calibration) via
``CalibratedClassifierCV`` with 5-fold cross-validation to ensure
that a predicted probability of 0.3 truly corresponds to a ~30% default rate.

---

## Evaluation Metrics

| Metric | Description | Credit Risk Context |
|---|---|---|
| **ROC-AUC** | Area under the ROC curve | Discrimination power: ability to rank defaulters above non-defaulters |
| **KS Statistic** | Max separation between CDFs | Regulatory standard in banking; values > 0.4 are considered good |
| **Gini Coefficient** | 2 × AUC − 1 | Normalized measure of discrimination (0 = random, 1 = perfect) |
| **F1 Score** | Harmonic mean of precision & recall | Balances false positives vs false negatives at the decision threshold |

### Expected Results

| Metric | Value |
|---|---|
| ROC-AUC | ~0.80 |
| KS Statistic | ~0.49 |
| Gini | ~0.61 |
| F1 Score | ~0.67 |

---

## Explainability

### SHAP Summary Plot (Global)

![SHAP Summary](outputs/plots/shap_summary.png)

Shows the global feature importance and direction of impact.
Each point is a customer; color indicates feature value magnitude.

### SHAP Waterfall Plot (Local)

![SHAP Waterfall](outputs/plots/shap_waterfall.png)

Explains a single prediction by decomposing the contribution of each feature
from the base value to the final probability.

---

## References

- **UCI German Credit Dataset**: Dua, D. and Graff, C. (2019). [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))
- **scikit-learn**: [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
- **SHAP**: Lundberg, S.M. & Lee, S.I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.

---

## Disclaimer

> ⚠️ This project is for **educational and portfolio purposes only**.
> It does not constitute financial or credit advice.
