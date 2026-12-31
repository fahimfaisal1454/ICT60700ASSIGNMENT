# Assignment 1 — Disease Prediction Using Machine Learning

## Overview and objectives

This project completes **Assignment 1: Disease Prediction Using Machine Learning** using the supplied file `diabetes Dataset.csv`. It builds a reproducible binary-classification workflow that predicts whether a patient has diabetes (`Outcome = 1`) from eight numerical clinical/demographic features.

Objectives:

- Audit the supplied dataset and handle missing or invalid values without data leakage.
- Compare three required classifiers: **Logistic Regression**, **Random Forest**, and **Support Vector Machine (RBF kernel)**.
- Use a stratified train/test split with a fixed random seed and apply feature scaling where needed.
- Evaluate each model with accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and classification report.
- Save trained models, metrics, reports, and figures, and identify the best model from the actual results.

---

## Dataset

The supplied file `diabetes Dataset.csv` was used without modification. It contains **768 rows and 9 columns**.

| Feature | Description | Observed range |
|---|---|---:|
| `Pregnancies` | Number of times pregnant | 0–17 |
| `Glucose` | Plasma glucose concentration | 44–199 |
| `BloodPressure` | Diastolic blood pressure | 24–122 |
| `SkinThickness` | Triceps skin-fold thickness | 7–99 |
| `Insulin` | 2-hour serum insulin | 14–846 |
| `BMI` | Body mass index | 18.2–67.1 |
| `DiabetesPedigreeFunction` | Diabetes pedigree function score | 0.078–2.42 |
| `Age` | Age in years | 21–81 |
| `Outcome` | Target: 0 = no diabetes, 1 = diabetes | 0 or 1 |

### Data quality audit

The complete machine-readable audit is in `results/metrics/data_quality_report.json`.

| Check | Observed result |
|---|---|
| Rows / columns | 768 / 9 |
| Data types | All nine columns are numeric (`int64` or `float64`) |
| Missing values | 0 |
| Duplicate rows | 0 |
| Non-finite values | 0 |
| Negative feature values | 0 |
| Target values | Only 0 and 1 |
| Class 0 (no diabetes) | 500 patients (65.10%) |
| Class 1 (diabetes) | 268 patients (34.90%) |
| `Glucose == 0` | 0 |
| `BloodPressure == 0` | 0 |
| `SkinThickness == 0` | 0 |
| `Insulin == 0` | 0 |
| `BMI == 0` | 0 |
| `Pregnancies == 0` | 111 (valid count, not a missing value) |

The supplied CSV has **no missing values, no duplicate rows, and no zero values in the five medical features** where zero would be physiologically implausible. The observed non-zero values, including high values such as `Insulin = 846` and `BMI = 67.1`, were retained as supplied; no outlier deletion or capping was performed.

---

## Preprocessing decisions

The raw dataset is read-only and is never modified. All model preprocessing is implemented inside scikit-learn `Pipeline` objects so that it is fitted on the training split only.

1. **Stratified train/test split first**
   - `train_test_split(..., test_size=0.20, random_state=42, stratify=y)`.
   - Result: **614 training rows** (400 class 0, 214 class 1) and **154 test rows** (100 class 0, 54 class 1).
   - The split is saved in `results/metrics/run_config.json`; the exact test rows and predictions are in `results/metrics/test_predictions.csv`.

2. **Zero-as-missing handling**
   - `ZeroAsMissingTransformer` converts zero to `NaN` only for `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`.
   - Reason: zero is not a plausible physiological measurement for these features and is conventionally treated as missing in Pima-style diabetes data.
   - `Pregnancies == 0` is a valid pregnancy count and is not altered. `Outcome == 0` is the negative class.
   - In this supplied CSV, all five medical-feature zero counts are **0**, so the missing-value path was executed as part of the pipeline but no values were actually replaced in this run.

3. **Median imputation fitted on training data only**
   - `SimpleImputer(strategy="median")` is the next pipeline step.
   - Median imputation is robust to skew and extreme measurements, avoids dropping rows, and is fitted on `X_train` only; the same learned training medians are applied to `X_test` when the saved pipeline is evaluated.
   - No test-set statistic is used to fit imputation.

4. **Feature scaling where required**
   - **Logistic Regression** and **SVM**: `StandardScaler` is added after imputation. Its mean and standard deviation are learned on the training split only.
   - **Random Forest**: no scaling; tree splits are invariant to monotonic scaling. It uses the same zero-as-missing and median-imputation steps followed by the unscaled imputed features.

5. **No resampling or feature selection**
   - The class imbalance (65.10% / 34.90%) is preserved and handled by stratified splitting.
   - No synthetic oversampling, undersampling, or test-set-based feature selection is used.

6. **Descriptive EDA only**
   - The correlation heatmap, class distribution, and feature distribution figures are computed on the full supplied dataset for descriptive reporting only. They are not used to fit model preprocessing or select features.

---

## Models implemented

All models were trained on the same 614-row training split and evaluated on the same 154-row held-out test split.

| Model | Model pipeline | Key hyperparameters | ROC-AUC input |
|---|---|---|---|
| Logistic Regression | Zero→NaN medical features → median imputer → `StandardScaler` → `LogisticRegression` | `solver="lbfgs"`, `alpha=1.0`, `max_iter=5000`, `random_state=42` | `predict_proba` probability of class 1 |
| Random Forest | Zero→NaN medical features → median imputer → `RandomForestClassifier` (no scaler) | `n_estimators=300`, `max_features="sqrt"`, `random_state=42`, `n_jobs=1` | `predict_proba` probability of class 1 |
| SVM (RBF) | Zero→NaN medical features → median imputer → `StandardScaler` → `SVC` | `kernel="rbf"`, `C=1.0`, `gamma="scale"`, `random_state=42`; probability calibration disabled | `decision_function` ranking score |

Implementation details for the installed scikit-learn 1.10 API: `LogisticRegression(alpha=1.0)` corresponds to the default L2 regularization strength `C = 1.0`; `SVC` is intentionally used without `probability=True` (deprecated in 1.10), and its decision-function score is a valid ranking score for ROC-AUC and ROC curves. The saved model metadata is in `models/training_metadata.json` and `results/metrics/run_config.json`.

---

## Evaluation metrics

All metrics are calculated on the held-out 154-row test set:

- **Accuracy**: fraction of all test patients classified correctly.
- **Precision, Recall, F1-score**: reported for the positive class `Outcome = 1` (diabetes). The classification report also reports class 0 and macro/weighted averages.
- **ROC-AUC**: area under the receiver operating characteristic curve, using predicted probability for Logistic Regression and Random Forest and decision-function score for SVM.
- **Confusion matrix**: counts of true negatives, false positives, false negatives, and true positives.
- **Classification report**: per-class and aggregate precision, recall, F1-score, and support.
- **Model selection criterion**: highest positive-class **F1-score**, with ROC-AUC and then accuracy as tie-breakers. F1 is used as the primary criterion because the target classes are imbalanced.

---

## Actual experimental results

The values below are copied from the executed project outputs (`results/metrics/model_comparison.csv`, `results/metrics/confusion_matrices.csv`, `results/metrics/classification_reports.txt`, and `results/metrics/best_model.json`). They are rounded to 4 decimal places here.

### Model comparison — held-out test set (n = 154; 100 no diabetes, 54 diabetes)

| Model | Accuracy | Precision (class 1) | Recall (class 1) | F1-score (class 1) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7078 | 0.5882 | 0.5556 | 0.5714 | 0.8263 |
| **Random Forest** | **0.8571** | **0.8077** | **0.7778** | **0.7925** | **0.9464** |
| SVM (RBF) | 0.8377 | 0.7636 | 0.7778 | 0.7706 | 0.8974 |

### Confusion matrices

Rows are actual classes and columns are predicted classes.

| Model | TN (actual 0, pred 0) | FP (actual 0, pred 1) | FN (actual 1, pred 0) | TP (actual 1, pred 1) |
|---|---:|---:|---:|---:|
| Logistic Regression | 79 | 21 | 24 | 30 |
| Random Forest | 90 | 10 | 12 | 42 |
| SVM (RBF) | 87 | 13 | 12 | 42 |

### Per-class classification report summary

| Model | Class / average | Precision | Recall | F1-score | Support |
|---|---|---:|---:|---:|---:|
| Logistic Regression | No Diabetes (0) | 0.7670 | 0.7900 | 0.7783 | 100 |
|  | Diabetes (1) | 0.5882 | 0.5556 | 0.5714 | 54 |
|  | Macro avg | 0.6776 | 0.6728 | 0.6749 | 154 |
|  | Weighted avg | 0.7043 | 0.7078 | 0.7058 | 154 |
| Random Forest | No Diabetes (0) | 0.8824 | 0.9000 | 0.8911 | 100 |
|  | Diabetes (1) | 0.8077 | 0.7778 | 0.7925 | 54 |
|  | Macro avg | 0.8450 | 0.8389 | 0.8418 | 154 |
|  | Weighted avg | 0.8562 | 0.8571 | 0.8565 | 154 |
| SVM (RBF) | No Diabetes (0) | 0.8788 | 0.8700 | 0.8744 | 100 |
|  | Diabetes (1) | 0.7636 | 0.7778 | 0.7706 | 54 |
|  | Macro avg | 0.8212 | 0.8239 | 0.8225 | 154 |
|  | Weighted avg | 0.8384 | 0.8377 | 0.8380 | 154 |

---

## Model comparison and best model

**Best-performing model: Random Forest.**

- Random Forest achieved the highest score on every reported comparison metric: accuracy **0.8571**, precision **0.8077**, recall **0.7778**, F1-score **0.7925**, and ROC-AUC **0.9464**.
- Using the declared selection criterion (highest positive-class F1-score), Random Forest ranks first (`F1 = 0.7925`), ahead of SVM (`F1 = 0.7706`) and Logistic Regression (`F1 = 0.5714`). This ranking is also unchanged under accuracy or ROC-AUC.
- Random Forest correctly classified **132 of 154** test patients, compared with **129** for SVM and **109** for Logistic Regression.
- Logistic Regression had the lowest thresholded classification performance on this split despite a relatively high ROC-AUC (0.8263), indicating that its ranking ability is better than its default-threshold precision/recall trade-off on the positive class.

The selection is based on one held-out test split and is not a claim of clinical superiority.

---

## Figures

All figures are saved under `results/figures/` as PNG files:

- `target_class_distribution.png` — class distribution of `Outcome`
- `correlation_heatmap.png` — Pearson correlation heatmap for features and `Outcome`
- `feature_distributions.png` — distributions of all eight features grouped by outcome
- `confusion_matrix_logistic_regression.png`
- `confusion_matrix_random_forest.png`
- `confusion_matrix_svm.png`
- `roc_curves.png` — ROC curves with AUC values for all three models
- `model_performance_comparison.png` — grouped comparison of accuracy, precision, recall, F1-score, and ROC-AUC

---

## Project structure

```text
Assignment1/
├── Assignment1.rtf
├── diabetes Dataset.csv
├── README.md
├── requirements.txt
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── results/
│   ├── figures/
│   │   ├── target_class_distribution.png
│   │   ├── correlation_heatmap.png
│   │   ├── feature_distributions.png
│   │   ├── confusion_matrix_logistic_regression.png
│   │   ├── confusion_matrix_random_forest.png
│   │   ├── confusion_matrix_svm.png
│   │   ├── roc_curves.png
│   │   └── model_performance_comparison.png
│   └── metrics/
│       ├── best_model.json
│       ├── class_distribution.csv
│       ├── classification_reports.txt
│       ├── confusion_matrices.csv
│       ├── data_quality_report.json
│       ├── feature_summary.csv
│       ├── model_comparison.csv
│       ├── per_class_metrics.csv
│       ├── roc_curve_data.csv
│       ├── run_config.json
│       ├── test_predictions.csv
│       └── zero_value_audit.csv
└── models/
    ├── logistic_regression.joblib
    ├── random_forest.joblib
    ├── svm.joblib
    └── training_metadata.json
```

---

## Installation

Run the commands from the `Assignment1` directory. Python 3.10+ is recommended; the project was executed and verified with **Python 3.14.7** on Windows 10 with:

- NumPy 2.5.4
- pandas 3.1.2
- scikit-learn 1.10.0
- Matplotlib 3.11.2
- joblib 1.6.0

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` lists:

```text
numpy>=1.26
pandas>=2.0
scikit-learn>=1.10
matplotlib>=3.8
joblib>=1.3
```

---

## How to run

From the `Assignment1` directory:

```bash
python src/preprocess.py
python src/train.py
python src/evaluate.py
```

- `src/preprocess.py` loads and audits the CSV, writes data-quality reports, and generates the three exploratory figures. It does not modify the source dataset.
- `src/train.py` builds the stratified split, trains all three pipelines on the training split only, saves the models and training metadata, writes `run_config.json`, and then runs evaluation automatically.
- `src/evaluate.py` reloads the saved models, evaluates them on the same held-out test split, and regenerates all comparison metrics, reports, and evaluation figures. It can be rerun independently after training.

Useful script entry points:

| Script | Main responsibility |
|---|---|
| `src/preprocess.py` | Dataset loading, audit, leakage-safe pipeline definitions, dataset reports, EDA figures |
| `src/train.py` | Model construction, training, model saving, metadata/config saving |
| `src/evaluate.py` | Metrics, classification reports, confusion matrices, ROC curves, comparison figures, best-model selection |

---

## Limitations and conclusion

### Limitations

- The dataset is small (768 patients) and only one stratified train/test split is reported; no cross-validation or external validation cohort was used.
- Models use fixed, reasonable baseline hyperparameters; no systematic hyperparameter tuning was performed.
- The test set (154 patients, 54 positive cases) gives limited precision for estimated metrics; confidence intervals are not reported.
- The class imbalance (34.90% diabetes) was handled by stratified sampling and metric choice, not by resampling or class weighting.
- The supplied CSV contains **zero zero-valued entries in the five medical features** and no missing values; therefore the zero-to-missing and median-imputation code was not triggered on actual entries in this run, although it is implemented and fitted inside the training-only pipelines for robustness.
- The SVM does not output calibrated probabilities; its ROC-AUC uses the `decision_function` ranking score.
- EDA correlations are descriptive and do not establish causality. Observed extreme values were retained because no domain-validated outlier rule was supplied.
- This is an educational machine-learning assignment, not a clinical diagnostic tool; predictions should not be used for patient care.

### Conclusion

All three required classifiers were trained and evaluated successfully on the supplied diabetes dataset with leakage-safe preprocessing and a reproducible stratified split. **Random Forest** was the best-performing model on the held-out test set, with **accuracy 0.8571**, **precision 0.8077**, **recall 0.7778**, **F1-score 0.7925**, and **ROC-AUC 0.9464**. SVM ranked second (F1 0.7706, ROC-AUC 0.8974), and Logistic Regression ranked third (F1 0.5714, ROC-AUC 0.8263). The complete metrics, reports, figures, and trained models are saved for reproduction.
