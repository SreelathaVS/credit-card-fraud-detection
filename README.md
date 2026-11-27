# Credit Card Fraud Detection

A machine learning notebook comparing five tree-based ensemble methods for detecting fraudulent credit card transactions in a highly imbalanced dataset. The project explores transaction patterns, model performance, and feature importance.

## Dataset

[Credit Card Fraud Detection — Kaggle (MLG-ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Attribute | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud prevalence | ~0.173% |
| Input features | 30 |
| Missing values | 0 |

The dataset covers two days of transactions by European cardholders in September 2013. `V1`–`V28` are anonymized PCA components; `Time` and `Amount` are the original numerical features. `Class` is the binary target (0 = legitimate, 1 = fraud).

## Workflow

1. Inspect dataset dimensions, missing values, and class imbalance.
2. Explore transaction timing, amounts, feature distributions, and correlations using visualizations.
3. Split the dataset into approximately 64% training, 16% validation, and 20% testing data using a fixed random seed (2018).
4. Train Random Forest, AdaBoost, CatBoost, XGBoost, and LightGBM models. Experiment with early stopping and five-fold cross-validation for boosting models (cross-validation is implemented for LightGBM).
5. Evaluate predictions using ROC-AUC, inspect confusion matrices for the first three classifiers, and visualize model-specific feature importance.

## Results

The following values are taken from the saved executable notebook outputs, rather than its rounded narrative summaries.

| Model | ROC-AUC | Evaluation set | Prediction type |
|---|---:|---|---|
| Random Forest | 0.8529 | Validation | Class labels |
| AdaBoost | 0.8332 | Validation | Class labels |
| CatBoost | 0.8578 | Validation | Class labels |
| XGBoost | 0.9778 | Test | Probability scores |
| LightGBM | 0.9473 | Test | Probability scores |

XGBoost achieved a test ROC-AUC of approximately **0.978** in the saved run. The results are not a strictly controlled comparison across all five models because the evaluation sets and prediction types differ. ROC-AUC based on continuous scores is preferable for evaluating ranking performance.

Random Forest feature importance highlights V17, V12, and V14 among the influential predictors. These are anonymized components, so their real-world meanings and causal effects cannot be inferred from the dataset.

## Why class imbalance matters

A classifier that always predicts legitimate transactions would achieve approximately 99.83% accuracy while detecting no fraud. ROC-AUC is used to examine discrimination beyond raw accuracy. In a real fraud detection system, precision, recall, PR-AUC, and threshold-dependent false-positive and false-negative costs should also be evaluated.

## Tech Stack

- Python, Jupyter Notebook
- NumPy, Pandas
- Matplotlib, Seaborn, Plotly
- Scikit-learn, XGBoost, CatBoost, LightGBM

## Run the Notebook

```bash
git clone https://github.com/SreelathaVS/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m pip install jupyter pandas numpy matplotlib seaborn plotly scikit-learn xgboost catboost lightgbm
jupyter notebook
```

Download `creditcard.csv` from the linked Kaggle dataset. Set the notebook's `PATH` variable to the directory containing that file, then open [`credit-card-fraud-detection-predictive-models.ipynb`](credit-card-fraud-detection-predictive-models.ipynb) and run the cells in order.

**Compatibility note:** The saved notebook was executed in an older Python 3.7 environment. Some library APIs (including boosting early-stopping arguments and AdaBoost options) may require compatible older versions or code updates before rerunning with current libraries.

## Limitations and Future Work

- Use stratified or time-aware splits and consistent probability-based evaluation on the same held-out data for all models.
- Evaluate PR-AUC, precision, recall, and business-cost-sensitive decision thresholds.
- Experiment with class weighting and training-only resampling.
- Correct the cross-validation feature-importance collection to use each fitted fold model rather than the earlier classifier object.
- Validate performance on newer transaction data before considering production use.

## References

- [Dataset — Kaggle / MLG-ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [Scikit-learn](https://scikit-learn.org/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [CatBoost](https://catboost.ai/)
- [LightGBM](https://lightgbm.readthedocs.io/)

This repository contains a notebook-based study of fraud detection using the public Kaggle dataset. The notebook retains its original reference section.
