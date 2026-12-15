# FraudShield 4.0 — Credit Card Fraud Detection & Risk Analytics

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Machine Learning](https://img.shields.io/badge/Domain-FinTech-teal) ![Database](https://img.shields.io/badge/Database-SQLite-blue)

An end-to-end machine learning internship project for identifying potentially fraudulent credit card transactions, explaining model predictions and evaluating the trade-off between fraud detection and false alarms through an interactive dashboard.

**Project ID:** ML-03 | **Domain:** FinTech | **Task:** Supervised binary classification

## Table of contents

- [Objectives](#objectives)
- [Features](#features)
- [Dataset](#dataset)
- [System architecture](#system-architecture)
- [Machine learning methodology](#machine-learning-methodology)
- [Project structure](#project-structure)
- [Installation and execution](#installation-and-execution)
- [Using the dashboard](#using-the-dashboard)
- [Evaluation and reports](#evaluation-and-reports)
- [Testing and troubleshooting](#testing-and-troubleshooting)
- [Limitations and future scope](#limitations-and-future-scope)

## Problem statement

Identify potentially fraudulent credit card transactions while balancing fraud detection performance against false alarms.

## Objectives

- Investigate severe class imbalance in credit card transaction data.
- Compare Logistic Regression, Random Forest and XGBoost classifiers.
- Evaluate models using precision-recall curves, confusion matrices and relevant classification metrics.
- Demonstrate single and batch transaction risk scoring.
- Explain individual predictions using SHAP and investigate threshold and financial trade-offs.
- Simulate continuous transaction screening and maintain a persistent investigation history.

## Features

| Module | Functionality |
| --- | --- |
| Overview | Dataset statistics, class distribution and recommended model |
| Model performance | Model comparison, precision-recall curves and confusion matrices |
| Single transaction | Score one transaction using manual features or a dataset example |
| Batch scanning | Upload CSV, score multiple rows, search, filter and export results |
| Threshold lab | Explore precision, recall, F1, false positive rate and confusion matrices at different cutoffs |
| Explainable AI | SHAP contributions for the 15 most influential features of a selected example |
| Class imbalance | Compare baseline, class weighting, undersampling, oversampling and SMOTE |
| Financial impact | Estimate detected and missed fraud amounts, review costs and hypothetical net benefit |
| Live simulation | Replay held-out transactions with start, pause, reset and speed controls |
| Transaction history | SQLite persistence, search, filtering, review status and CSV export |
| Reports | Download generated evaluation artifacts |
| Help & setup | Dataset and application usage guidance |

## Dataset

**Source:** [Credit Card Fraud Detection — Kaggle (MLG-ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The original dataset contains European cardholder transactions from September 2013.

| Statistic | Original dataset |
| --- | ---: |
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud proportion | 0.173% |

After duplicate removal: **283,726** transactions, including **283,253 legitimate** and **473 fraudulent** (0.167% fraud).

| Column | Description |
| --- | --- |
| `Time` | Seconds elapsed since the first recorded transaction |
| `V1`–`V28` | Anonymized PCA-transformed numerical features |
| `Amount` | Transaction amount in original dataset units |
| `Class` | Target: 0 = legitimate, 1 = fraudulent |

The model requires 30 numerical input features. Ordinary card numbers, merchant names or payment amounts alone cannot substitute for the PCA features. The dataset is not bundled with the repository; download it separately.

## System architecture

```mermaid
flowchart TD
    A[Historical creditcard.csv] --> B[Validation and duplicate removal]
    B --> C[Stratified train / validation / test split]
    C --> D[Train three weighted classifiers]
    D --> E[Validation: select model and thresholds]
    E --> F[Test evaluation and saved model bundles]
    F --> G[Streamlit dashboard]
    H[Single input / CSV / replay] --> G
    G --> I[Risk scoring and fraud flags]
    I --> J[SQLite history and review]
    F --> K[SHAP and evaluation reports]
    C --> L[Imbalance experiments and validation scenarios]
    L --> G
    K --> G
```

## Machine learning methodology

1. Read the CSV, select the required columns, remove exact duplicates and validate finite numerical values and binary labels.
2. Split the data into 60% training, 20% validation and 20% testing using stratification and random state 42.
3. Fit the classifiers on training data only. Logistic Regression uses a StandardScaler pipeline.
4. Select each model's threshold by maximizing validation F1-score; select the recommended model by validation Average Precision.
5. Evaluate the models on the separate test set and save fitted model bundles and evaluation artifacts.
6. Generate validation predictions for threshold and financial analysis and held-out examples for simulation.

### Models

| Model | Configuration | Imbalance handling |
| --- | --- | --- |
| Logistic Regression | StandardScaler, max_iter=1000 | Balanced class weights |
| Random Forest | 100 trees, max_depth=16 | Balanced subsample weights |
| XGBoost | 200 trees, max_depth=5, learning_rate=0.1 | Negative-to-positive class count ratio |

### Class imbalance experiments

Five Logistic Regression variants are compared under a consistent split: baseline, class weighting, random undersampling, random oversampling and SMOTE (Synthetic Minority Oversampling Technique). Scaling is fitted on training data; resampling is applied only to training data. Validation data selects thresholds and test data measures performance.

### Risk scoring

```python
probability_output = model.predict_proba(X)[:, 1]
risk_score = probability_output * 100
flagged = probability_output >= threshold
```

A flagged transaction requires review; an unflagged transaction is not guaranteed safe. Scores are uncalibrated model outputs, not verified real-world fraud probabilities. Threshold Lab changes are exploratory and do not overwrite the saved model threshold.

### Explainability and financial analysis

SHAP uses linear or tree explainers depending on the selected classifier. Contributions indicate changes in model output relative to a reference, not causal evidence or necessarily percentage points. PCA features have no known original semantic meaning.

Financial analysis uses validation labels and amounts:

`Estimated net benefit = detected fraud amount × assumed prevention fraction − total flagged transactions × review cost`

This is a hypothetical scenario, not measured bank savings.

## Project structure

```text
FraudShield/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── creditcard.csv                 # Download separately
│   ├── demo_transactions.csv          # Generated by training
│   └── simulation_transactions.csv    # Generated by preparation
├── models/                            # Generated .joblib bundles
├── reports/                           # Generated JSON, CSV and PNG files
├── database/
│   └── history.db                     # Created during application use
├── src/
│   ├── __init__.py
│   ├── train.py                       # Training and evaluation
│   ├── predict.py                     # Input validation and scoring
│   ├── prepare_advanced.py            # Validation and simulation artifacts
│   ├── imbalance.py                   # Resampling experiments
│   ├── advanced.py                    # Metrics, SHAP, financials and SQLite
│   └── pages.py                       # Advanced dashboard pages
├── tests/
│   └── test_advanced.py
├── app.py                             # Streamlit entry point
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and execution

### Prerequisites

Python 3.11 or 3.12 is recommended. Install Git if cloning the repository and use a terminal or VS Code. On macOS, XGBoost may require the OpenMP runtime:

```bash
brew install libomp
```

This command requires Homebrew.

### 1. Open the project directory

Download or clone the repository using its GitHub Code menu, then open the FraudShield directory in a terminal.

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Prepare folders and dataset

Create `data`, `models` and `reports` if they are missing. On macOS/Linux:

```bash
mkdir -p data models reports database
```

On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path data,models,reports,database
```

Download and extract the Kaggle dataset into `data/creditcard.csv`.

### 5. Train models and generate advanced reports

```bash
python -m src.train
python -m src.prepare_advanced
python -m src.imbalance
```

Training may take several minutes or longer depending on hardware. Existing compatible models can be reused by skipping `src.train` only if the dataset and original training split are unchanged. Regenerate all artifacts when changing the dataset or training methodology.

### 6. Run tests and launch

```bash
python -m unittest discover -s tests
python -m streamlit run app.py
```

Open <http://localhost:8501> or the URL printed in the terminal.

For subsequent launches, activate the existing environment and run Streamlit again. Press Ctrl+C to stop the server.

## Using the dashboard

- **Single transaction:** Choose a model and example, or enter all required numerical features; submit to see the risk score and screening decision.
- **Batch scanning:** Upload a CSV containing `Time`, `V1` through `V28`, and `Amount`. The `Class` label is not required for inference. Search or filter the results and export the scored CSV.
- **Threshold lab:** Adjust the cutoff to observe false alarms, missed fraud and evaluation metrics on validation data.
- **Explainable AI:** Select a held-out example and request its SHAP explanation.
- **Class imbalance:** Inspect the generated comparison table and charts for five balancing strategies.
- **Financial impact:** Adjust review cost, prevention fraction and threshold to evaluate hypothetical financial outcomes.
- **Live simulation:** Start or pause replay of up to 1,000 held-out transactions, with 1–20 transactions per tick. Reset clears the current replay view, not the database.
- **Transaction history:** Search records, filter by fraud flag, update review status (Pending, Investigated or Dismissed), and export CSV. Review status does not retrain the model.
- **Reports:** Download evaluation artifacts for documentation and presentation.

## Evaluation and reports

Accuracy alone is misleading: predicting every original transaction as legitimate would achieve approximately 99.83% accuracy while detecting no fraud.

| Metric | Interpretation |
| --- | --- |
| Precision | TP / (TP + FP): fraction of flags that are actual fraud |
| Recall | TP / (TP + FN): fraction of actual fraud detected |
| F1-score | Harmonic mean of precision and recall |
| Average Precision | Summary of precision-recall performance |
| ROC-AUC | Ranking discrimination between classes |
| False positive rate | FP / (FP + TN): fraction of legitimate transactions flagged |

| Artifact | Contents |
| --- | --- |
| `reports/metrics.json` | Model metrics, thresholds, curves and confusion matrices |
| `reports/model_comparison.csv` | Actual classifier comparison |
| `reports/precision_recall.png` | Test-set precision-recall curves |
| `reports/confusion_matrix.png` | Recommended model's test confusion matrix |
| `reports/imbalance.csv` | Five imbalance experiment results |
| `reports/validation_*.csv` | Internal validation predictions for scenario analysis |

### Observed held-out test results (14 December 2026)

| Model | Precision | Recall | F1 | AP | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 88.61% | 73.68% | 80.46% | 68.65% | 96.46% |
| Random Forest | 93.15% | 71.58% | 80.95% | 79.30% | 94.94% |
| XGBoost | 98.61% | 74.74% | 85.03% | 81.50% | 96.39% |

XGBoost leads on precision, recall, F1 and AP; Logistic Regression has slightly higher ROC-AUC. XGBoost misses approximately 25.26% of actual fraud cases. Its displayed decision threshold is 95.13/100.

### Validation threshold experiment

At the displayed cutoff: TN = 56,647, FP = 4, FN = 17, TP = 77; precision 95.06%, recall 81.91%, F1 88.00%, FPR 0.01% (rounded). These are validation results, not test results.

### Class imbalance results (held-out test)

| Technique | Test AP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Baseline | 0.6950 | 0.8293 | 0.7158 | 0.7684 |
| Class weighting | 0.6865 | 0.8861 | 0.7368 | 0.8046 |
| Undersampling | 0.3689 | 0.4933 | 0.3895 | 0.4353 |
| Oversampling | 0.6866 | 0.8861 | 0.7368 | 0.8046 |
| SMOTE | 0.6887 | 0.8734 | 0.7263 | 0.7931 |

Class weighting and oversampling tie on displayed F1 (0.8046); baseline has the highest test AP. Undersampling performs worst in this experiment.

### Financial scenario (validation only)

At threshold 95.13%, detected amount 7,145.12, missed amount 2,921.51, review cost 405.00 (81 flags at 5 each), assumed prevention 80%, and displayed hypothetical benefit 5,311.10 dataset monetary units. These are not realized savings.

Evidence: dashboard screenshots supplied by the author. Raw evaluation exports and the standalone test precision-recall curve were not supplied for this documentation revision; regenerate them using the commands above to independently verify the results.

## Technology stack

| Area | Tools |
| --- | --- |
| Language and data processing | Python, Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost, Imbalanced-learn |
| Explainable AI | SHAP |
| Interface and visualization | Streamlit, Plotly, Matplotlib, Seaborn |
| Persistence | SQLite, Joblib |
| Testing | Python unittest |

## Testing and troubleshooting

The included unit tests cover threshold metrics and financial calculations. They do not replace full UI and model integration testing.

| Issue | Suggested resolution |
| --- | --- |
| XGBoost cannot load libomp.dylib | On macOS run `brew install libomp` |
| SHAP dependency installation fails | Recreate the environment with Python 3.11 or 3.12 |
| Dataset not found | Check `data/creditcard.csv` and the working directory |
| Model or report missing | Run the training and preparation commands |
| Imbalance report missing | Run `python -m src.imbalance` |
| Streamlit command not found | Activate the environment and install requirements |

## Privacy and repository hygiene

Do not commit raw datasets, local database records, trained model binaries or virtual environments. The supplied `.gitignore` excludes these generated artifacts. Only load trusted Joblib model files. Do not enter real card numbers or sensitive payment information into this prototype.

## Limitations and future scope

FraudShield is an educational research prototype, not a production payment authorization system. It uses historical anonymized data, a random stratified split rather than prospective temporal validation, uncalibrated scores and simulated monitoring. False positives and false negatives remain possible.

Potential future improvements include probability calibration, temporal validation, model drift monitoring, secure API integration, authentication, larger and more recent datasets, and automated integration testing. Real banking deployment would require compatible feature transformations, security controls and regulatory review.

## Author

**Vishal Bagdi**  
B.Tech — Computer Science and Engineering  
National Institute of Technology, Hamirpur

Developed as a Machine Learning internship project (ML-03).

## Acknowledgements

- MLG-ULB and Kaggle for the Credit Card Fraud Detection dataset.
- The open-source Python, Scikit-learn, XGBoost, SHAP and Streamlit communities.

## Testing evidence and demonstration results

The earlier documentation run recorded two passing unit tests and successful Python compilation. A new local test run has not been independently verified. Run `python -m unittest discover -s tests -v` before submission.

| Example | Score / 100 | Threshold / 100 | Decision |
| --- | ---: | ---: | --- |
| Fraud example 6 | 99.8867 | 95.13 | Flagged |
| Legitimate example 2 | 0.0013 | 95.13 | Not flagged |

The built-in batch demonstration scanned 10 rows, flagged 3 and did not flag 7. This selected example is not a representative fraud prevalence estimate. Replay demonstration processed 30 transactions with zero flags; it is not a live bank feed.


## Project Screenshots

### 1. Fraud Monitoring Overview

![Overview](screenshots/overview.png)

### 2. Model Evaluation

![Model Evaluation](screenshots/model_performance.png)

### 3. Legitimate Transaction Detection

![Legitimate Transaction](screenshots/Legitimate.png)

### 4. Fraudulent Transaction Detection

![Fraudulent Transaction](screenshots/fraudulent.png)

### 5. Batch Transaction Screening

![Batch Prediction](screenshots/batch_prediction.png)

### 6. Threshold Optimization Lab

![Threshold Lab](screenshots/threshold.png)

### 7. Explainable AI (SHAP)

![Explainable AI](screenshots/shap.png)

### 8. Class Imbalance Analysis

![Class Imbalance](screenshots/imbalance.png)

### 9. Financial Impact Analysis

![Financial Impact](screenshots/financial.png)

### 10. Live Transaction Simulation

![Live Simulation](screenshots/simulation.png)

### 11. Transaction History

![Transaction History](screenshots/history.png)

## Project report

[FraudShield project report (PDF)](project_report.pdf) — place the PDF alongside this README.

## References

- [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [Scikit-learn](https://scikit-learn.org/stable/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [Imbalanced-learn](https://imbalanced-learn.org/stable/)
- [SHAP](https://shap.readthedocs.io/)
- [Streamlit](https://docs.streamlit.io/)
- [SQLite](https://www.sqlite.org/docs.html)
