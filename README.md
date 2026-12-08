# Missing Data: Mechanisms, Imputation and Their Impact on Classification

> Real-world data is rarely complete, and the *reason* values are missing matters as much as *how many* are missing. This project injects **30% missingness** into two benchmark datasets under three mechanisms (**MCAR**, **MAR** and **MNAR**). It then compares **Mean**, **k-NN** and **Iterative (MICE)** imputation by their effect on a downstream classifier.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-imputation-f7931e)
![mdatagen](https://img.shields.io/badge/mdatagen-missingness%20simulation-8a2be2)
![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20beff)

---

## Overview

| Dataset | Samples | Task | Feature types |
|---|---|---|---|
| [Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) | 569 | Malignant vs. benign | 30 continuous |
| [Adult Income](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset) | 48,842 | Income > $50K | Mixed numerical and categorical |

Both datasets start **complete**. Controlled missingness is injected with the [`mdatagen`](https://github.com/ArthurMangussi/pymdatagen) library, so every imputation result can be traced back to a known mechanism.

### The three missingness mechanisms

| Mechanism | Meaning | Example |
|---|---|---|
| **MCAR**: Missing Completely At Random | Missingness has no relation to any value | A sensor drops readings at random |
| **MAR**: Missing At Random | Missingness depends on *other observed* features | Older patients skip a particular test more often |
| **MNAR**: Missing Not At Random | Missingness depends on the *missing value itself* | High earners don't report their income |

## Pipeline

1. **Preprocessing**
   - *Breast Cancer:* drop the empty trailing column, label-encode `diagnosis`, standardise the numeric features.
   - *Adult:* label-encode binary categoricals, one-hot encode multi-class categoricals.
   - Plot correlation heatmaps to see the feature dependencies that MAR and MNAR rely on.
2. **Missingness injection.** A reusable `generate_multivariate_missingness()` wrapper applies MCAR, MAR or MNAR at a 30% global missing rate.
3. **Stratified train-test split.**
4. **Imputation** with scikit-learn: `SimpleImputer(mean)`, `KNNImputer(k=5)` and `IterativeImputer(max_iter=100)`.
5. **Downstream evaluation.** A **Decision Tree** classifier is trained on each imputed dataset and evaluated with a classification report (precision, recall, F1).

## Results (macro F1 on the test set)

| Dataset | Mechanism | Mean | k-NN | Iterative |
|---|---|:---:|:---:|:---:|
| Breast Cancer | MCAR | — | **0.95** | 0.91 |
| Breast Cancer | MAR | 0.84 | 0.88 | **0.93** |
| Breast Cancer | MNAR | 0.90 | 0.87 | **0.93** |
| Adult | MAR | 0.69 | **0.70** | 0.69 |
| Adult | MNAR | **0.72** | **0.72** | — |

*"—" marks a configuration whose output was not saved in the notebook.*

## Key Takeaways

- **Model-based imputation wins on structured, correlated data.** On Breast Cancer, whose features are strongly inter-correlated (radius, perimeter, area and so on), **Iterative Imputation** comes out on top under MAR and MNAR. It recovers missing values from the features they depend on.
- **Mean imputation struggles under MAR.** It ignores the dependency that drives the missingness, and macro F1 drops to 0.84, against 0.93 for Iterative.
- **On Adult the imputers barely differ.** Most features are one-hot categorical with weak correlations, so all three imputers land within about 0.01 F1. Here the minority class (> $50K) is the real bottleneck, not the imputation.
- **The mechanism matters.** The same imputer can rank first or last depending on *why* the data is missing, so finding the mechanism should come before choosing an imputer.

## Repository Structure

```
Missing-Data-Imputation-Analysis/
├── T04_up202108724.ipynb                    # Main notebook: missingness simulation + imputation benchmark
├── T04_Tutorial.ipynb                       # Course tutorial used as reference
├── adult.csv                                # Adult Income dataset
├── adult_correlations.png                   # Mixed-type correlation heatmap (Adult)
├── breast_cancer_correlation_heatmap.png    # Correlation heatmap (Breast Cancer)
└── iris_dataset_correlation_heatmap.png     # Extra heatmap (not used in the main analysis)
```

## How to Run

```bash
pip install pandas numpy scikit-learn mdatagen matplotlib seaborn scipy kagglehub jupyter
jupyter notebook T04_up202108724.ipynb
```

## Limitations & Next Steps

- In `run_logistic_regression`, the imputer is fitted on the test set separately. It should be **fitted on the training set only** and then applied to the test set, to avoid leakage. Despite its name, the function trains a **Decision Tree**.
- The *Adult + MCAR* cells reuse the Breast Cancer train-test split, so those results were left out of the table above.
- Next steps: average the results over several random seeds, compare missing rates of 10%, 30% and 50%, and add imputers such as MissForest and GAIN, plus imputation-quality metrics (RMSE against the true values).

## Tech Stack

Python · pandas · NumPy · scikit-learn · mdatagen · SciPy · Matplotlib · seaborn · kagglehub · Jupyter

---

*Individual assignment on missing data and imputation (Data-Centric AI).*
