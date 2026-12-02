# Lab 04: Data Pipeline and Quality

## Goal and Problem Definition

The objective is to predict whether annual income exceeds
USD 50,000 using fourteen census attributes. The task is
binary classification. The input combines numerical and
categorical variables, including education, occupation,
working hours and demographic characteristics.

Accuracy measures the proportion of correct predictions.
F1 measures the balance between precision and recall for
the higher-income class. Both metrics are necessary
because the classes are not equally represented.

The pipeline must be reproducible and prevent data leakage.
The test dataset must not influence imputation, clipping,
scaling, category encoding or model training. Data quality
issues must be reported rather than silently discarded.
Historical demographic biases also limit the appropriate
real-world use of the resulting classifier.

## Ingestion

Source: Original UCI Adult files (OpenML fallback).

Raw shape: 48842 rows and 15 columns.

The original values were saved before cleaning.

## Schema Validation

| column | observed_dtype | missing_count |
| --- | --- | --- |
| age | int64 | 0 |
| workclass | category | 2799 |
| fnlwgt | int64 | 0 |
| education | category | 0 |
| education-num | int64 | 0 |
| marital-status | category | 0 |
| occupation | category | 2809 |
| relationship | category | 0 |
| race | category | 0 |
| sex | category | 0 |
| capital-gain | int64 | 0 |
| capital-loss | int64 | 0 |
| hours-per-week | int64 | 0 |
| native-country | category | 857 |
| income | category | 0 |

The complete range, category, type, duplicate and missing
value checks are recorded in results/validation_report.csv.

## Cleaning and Transformation

- Stratified 70/30 split, random state 42.
- Initial training records: 34189.
- Exact training duplicates removed: 15.
- Final training records: 34174.
- Test records retained: 14653.
- Numeric missing values: training median.
- Categorical missing values: training mode.
- Numeric clipping: training first and 99th percentiles.
- Numeric features standardized after clipping.
- Categorical features one-hot encoded.
- Unseen test categories ignored by the encoder.

All preprocessing statistics were fitted on training data.
The test set was transformed without removing records.

## Feature Engineering

capital_net = capital-gain - capital-loss

hours_per_age = hours-per-week / (age - 16)

Two Logistic Regression models were fitted to compare
the original features against the engineered features.

## Results

| configuration | train_rows | test_rows | processed_features | accuracy | f1 |
| --- | --- | --- | --- | --- | --- |
| baseline | 34174 | 14653 | 105 | 0.851498 | 0.656131 |
| with_features | 34174 | 14653 | 107 | 0.854637 | 0.664884 |

## Label Quality Audit

Conflicting duplicate-feature groups: 5.

Rows in those groups: 10.

Fifty records were selected using random state 42.
Automated checks found 0 sampled
records with possible impossible or inconsistent values.

The sample is stored in results/audit_sample_50.csv.
Automated findings and manual review status are stored
in results/audit_review_50.csv.

Manual inspection status: COMPLETED. All 50 sampled records were reviewed. No impossible values were identified. Two records contained missing workclass and occupation values, consistent with the missing-value policy.

## Reproducibility

The processed dataset is stored under data/adult/.

SHA256: fb508f1519f6cabcb9d9b45155220ac48db3b541037911873c83db5443843548

The configuration and hash are recorded in config.yaml
and results/processed_sha256.txt.

Run from repository root:

    .venv/Scripts/python.exe lab04/src/run_lab04.py

The fitted feature-engineering preprocessor is saved
as results/preprocessor.joblib.

## Conclusions

1. Train-only imputation, clipping, scaling and encoding
   prevent the test dataset from influencing fitted
   preprocessing statistics. All test rows were preserved.

2. Accuracy changed from 0.8515 to
   0.8546 after feature engineering.
   F1 changed from 0.6561 to
   0.6649. Derived features should be
   assessed using measured performance rather than
   assuming that additional features improve a model.

3. The audit identified 5 conflicting
   feature groups containing 10 records.
   Label quality and historical demographic biases
   must be considered when interpreting model results.

## Environment

See results/versions.txt. The Python and PyArrow
deviations documented in Lab 01 also apply.
