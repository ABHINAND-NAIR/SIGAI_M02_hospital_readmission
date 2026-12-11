# SIGAI_M02 — Hospital Stay and Readmission Prediction

Linear Regression and Logistic Regression on the **Diabetes 130-US Hospitals for Years
1999-2008** dataset (UCI).

**ACM SIGAI ML Tasks, Season 2 — Task 2.**

Two targets from the same 101,766 hospital encounters:

| Target | Type | Model |
|---|---|---|
| `time_in_hospital` — days in hospital (1–14) | regression | Linear Regression |
| readmitted within a week (`readmitted == "<30"`) | classification | Logistic Regression |

Inputs are the seven numeric columns named in the brief — `num_lab_procedures`,
`num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`,
`number_inpatient`, `number_diagnoses` — plus `time_in_hospital` for the classifier, which
the brief explicitly permits.

---

## Results

Test set (20%, never used for any decision):

| | Baseline | Model |
|---|---|---|
| **Regression** — MAE | 2.343 days | **1.938 days** |
| **Regression** — RMSE | 2.979 days | **2.543 days** |
| **Regression** — R² | 0.000 | **0.271** |
| **Classification** — accuracy | 0.8884 | 0.8887 → 0.7325 at the chosen threshold |
| **Classification** — recall | 0.000 | **0.394** |
| **Classification** — F1 | 0.000 | **0.247** |
| **Classification** — ROC-AUC | 0.500 | **0.630** |

Train-to-test gaps are ≤ 0.0013 for both models, so neither overfits. The interesting
result is the opposite of overfitting: **eight administrative counts simply do not contain
much information**, and the notebook shows how to measure that rather than hide it.

## Approach in short

1. **Verify the brief's claim that no cleaning is needed** rather than assume it: the eight
   permitted columns contain zero `?` placeholders, zero missing values and no categorical
   text. The dataset's `?` values are all in columns this task excludes.
2. **Stratified 60/20/20 split.** Train fits the models, validation chooses the
   classification threshold, test is touched once at the end.
3. **Regression first:** baseline (always predict the mean) versus Linear Regression, the
   fitted equation written out, intercept and five coefficients interpreted in days, then
   MAE / MSE / RMSE / R², actual-vs-predicted and residual-vs-predicted plots, a residual
   distribution, and an MSE recomputed **by hand** on five test rows (matches scikit-learn
   to four decimals).
4. **Then classification:** baseline (always "not readmitted") versus Logistic Regression,
   coefficients as odds ratios, one patient's probability rebuilt by hand from the
   intercept and eight terms (z = −1.615, p = 0.166, matching `predict_proba`), confusion
   matrix, the full metric set, and a threshold swept on **validation only**.
5. **Explain why accuracy is misleading**, using the baseline as the proof: predicting
   "nobody is readmitted" scores 88.84% accuracy while catching zero readmissions, and the
   fitted model at the default 0.50 threshold scores 88.87% while catching 1.8%.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

```bash
jupyter notebook SIGAI_M02_hospital_readmission.ipynb
```

Then **Kernel → Restart & Run All**. The notebook runs top to bottom from a fresh kernel
with `SEED = 42` and no manual steps.

The dataset is **not** included. Download the *Diabetes 130-US Hospitals for Years
1999-2008* dataset from
<https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008> and
put `diabetic_data.csv` in `data/`.

```
.
├── SIGAI_M02_hospital_readmission.ipynb   # code + outputs + written answers (Q1-Q4)
├── README.md
├── requirements.txt
└── data/diabetic_data.csv                 # not submitted
```

## What is in the notebook

| Section | Contents |
|---|---|
| Q1 | Both models fitted once, train vs test comparison, cross-validation, residual summary, why each model suits only its own target |
| Q2 | Both targets defined, feature-target relationships, why one needs Linear and one Logistic, the `<30` proxy limitation |
| Q3 | Baseline + Linear Regression, fitted equation, coefficient interpretation, four error metrics, two diagnostic plots, MSE verified by hand |
| Q4 | Baseline + Logistic Regression, odds ratios, by-hand probability, confusion matrix, full metrics, threshold chosen on validation, why accuracy misleads |

## Notes and limitations

* **The label is `<30` days, not 7.** This dataset records no finer readmission window, so
  the classification target is broader than the brief asks for. That is stated up front in
  the notebook because it makes the task harder, not easier.
* **No feature engineering was attempted.** The brief fixes the feature list, so inventing
  columns would be answering a different question. The honest conclusion is that the
  information ceiling is the data.
* **The regression residuals are right-skewed and structurally bounded** by the 1–14 day
  scale, so classical normal-theory confidence intervals would be unreliable even though
  the coefficients themselves are usable for interpretation.
* **The classifier's precision is 0.18 at the chosen threshold** — four out of five flags
  are false alarms. No threshold can fix that; it needs better inputs.
* Published work on this dataset rarely exceeds ROC-AUC ≈ 0.70 even with far more
  features, so 0.630 from eight columns is in line with the literature.
