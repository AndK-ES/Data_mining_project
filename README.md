# Bank Account Fraud (BAF) Detection — Data Mining Group Project

A comprehensive data mining pipeline for detecting fraudulent bank account applications, developed as a group project. This project explores the full data mining lifecycle: from exploratory data analysis and preprocessing through model training, ensemble methods, and evaluation.

## Dataset

- [Bank Account Fraud Dataset (NeurIPS 2022) - Base.csv](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)


## Project Structure

```
.
├── data/raw/                        # Raw datasets (creditcard.csv, Dataset_BAF/)
├── notebooks/
│   ├── init/                        # Deepnote initialization notebook
│   ├── eda/                         # Exploratory data analysis & integration
│   ├── preprocessing/               # Transformations, missing values, feature selection,
│   │                                # noise/outlier treatment, instance selection, balancing
│   └── models/
│       ├── simple/                  # kNN, Decision Tree, SVM, Naive Bayes, Logistic Regression
│       └── ensemble/                # Bagging, AdaBoost, Stacking, Gradient Boosting, Voting
├── src/
│   ├── preprocessing.py             # Configurable sklearn/imblearn pipeline builder
│   └── tratamiento_ruido.py         # Noise filtering utilities
├── artifacts/
│   ├── plots/                       # Performance curves, confusion matrices
│   ├── tables/                      # Metrics, coefficients
│   ├── voting/                      # Voting ensemble outputs
│   ├── feature_selection/           # Selection results, importance scores
│   └── src_artifacts/               # Source-generated artifacts
├── README.md
└── requirements.txt
```

## Pipeline Architecture

The core pipeline (`src/preprocessing.py`) is an `imblearn.Pipeline` with configurable stages:

| Stage | Step | Description |
|-------|------|-------------|
| 1 | `convert_na` | Convert sentinel negative values to NaN |
| 2 | `imputacion` | Iterative imputation for missing values |
| 3 | `transformador` | Standard scaling + one-hot encoding |
| 4 | `cleaner_ruido` | Noise filtering (TomekLinks / OneSidedSelection) |
| 5 | `balanceo_instancias` | Imbalanced data handling (RandomUnderSampler / NearMiss) |
| 6 | `seleccion_features` | LASSO L1 feature selection |
| 7 | `clasificador` | Any sklearn-compatible classifier |

## Models

**Simple models:** kNN, Decision Tree, SVM, Naive Bayes, Logistic Regression  
**Ensemble models:** Bagging, AdaBoost, Stacking, Gradient Boosting, Voting

## Requirements

```bash
pip install -r requirements.txt
```
