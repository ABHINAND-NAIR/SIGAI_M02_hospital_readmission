# SIGAI M02: Hospital Stay and Readmission Prediction

For this task, I applied Linear and Logistic Regression to the Diabetes 130-US Hospitals for Years 1999-2008 dataset from UCI.

ACM SIGAI ML Tasks, Season 2: Task 2.

I looked at two different targets using the same 101,766 hospital records:

| Target | Type | Model |
|---|---|---|
| `time_in_hospital` (days in hospital, 1-14) | regression | Linear Regression |
| readmitted within a week (`readmitted == "<30"`) | classification | Logistic Regression |

The input features are the seven numeric columns the brief specified: `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, and `number_diagnoses`. For the classification model, I also included `time_in_hospital`, which the brief allowed me to use.

## Results

I used a test set (20% of the data) that I never touched during the model fitting process:

| | Baseline | Model |
|---|---|---|
| Regression: MAE | 2.343 days | **1.938 days** |
| Regression: RMSE | 2.979 days | **2.543 days** |
| Regression: R² | 0.000 | **0.271** |
| Classification: accuracy | 0.8884 | 0.8887 → 0.7325 at chosen threshold |
| Classification: recall | 0.000 | **0.394** |
| Classification: F1 | 0.000 | **0.247** |
| Classification: ROC-AUC | 0.500 | **0.630** |

The train-to-test gaps are tiny (≤ 0.0013), so I didn't have a problem with overfitting. The main takeaway is that these eight administrative counts don't provide much signal. I wanted to show exactly how much info they actually provide rather than trying to hide the models' limitations.

## What I did

1. I checked the brief's claim about cleaning. The eight columns don't have any missing `?` placeholders or strange categorical text. Any `?` values in the dataset were in columns I didn't need to use anyway.
2. I split the data 60/20/20. The training data fit the models, the validation data helped me pick the classification threshold, and the test data was only used once at the very end.
3. For regression, I compared the baseline (just predicting the mean) to the Linear Regression model. I wrote out the equation, explained the intercept and coefficients in terms of days, calculated the error metrics, and plotted the residuals. To be sure, I manually recomputed the MSE for five test rows to see if it matched the scikit-learn output.
4. For classification, I compared the baseline (predicting no one gets readmitted) to the Logistic Regression. I converted the coefficients to odds ratios and manually rebuilt the probability for one patient to confirm my understanding of `predict_proba`. I then swept the threshold using only the validation data.
5. I also looked at why accuracy isn't the best metric here. If you just predict that nobody gets readmitted, you get 88.84% accuracy but catch zero cases, which isn't useful for a hospital.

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

After opening, select Kernel → Restart & Run All. Everything runs from a fresh kernel using `SEED = 42`.

I didn't include the data file because it's too large. You can download the *Diabetes 130-US Hospitals for Years 1999-2008* dataset from <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008> and place `diabetic_data.csv` in the `data/` folder.

```
.
├── SIGAI_M02_hospital_readmission.ipynb   # code + outputs + written answers (Q1-Q4)
├── README.md
├── requirements.txt
└── data/diabetic_data.csv                 # not submitted
```

## Contents

| Section | What I covered |
|---|---|
| Q1 | Fitting the models, comparing train/test performance, cross-validation, and picking the right models for the targets |
| Q2 | Defining targets, looking at how features relate to targets, and noting the `<30` proxy limitation |
| Q3 | The regression work: baseline vs model, interpreting coefficients, and error diagnostics |
| Q4 | The classification work: odds ratios, confusion matrices, and why I chose the specific threshold |

## Notes and limitations

* The label `<30` days isn't exactly a week. The dataset doesn't have a 7-day window, so I had to use the broader label provided. I mentioned this in the notebook since it makes predicting harder.
* I didn't perform any fancy feature engineering. Since the brief gave a fixed list of features, I wanted to stick to them to answer the specific question asked.
* The regression residuals are right-skewed because stay length is physically bounded (1-14 days). Classical confidence intervals aren't perfectly reliable here, even if the coefficients themselves are still helpful.
* The precision of the classifier is quite low (0.18) at the threshold I picked. It means a lot of false alarms, but given the limited features, this was the best balance I could find.
* Other published studies using this dataset usually get a ROC-AUC around 0.70 with much more data, so my 0.630 using just eight features seems pretty reasonable.