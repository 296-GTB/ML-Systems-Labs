# Lab 01: Environment and First System Measurements

## Goal

Establish a reproducible Python environment, train two baseline
classifiers, measure their system costs, and evaluate deployment
suitability for Cloud, Edge, Mobile and TinyML.

## Method

The Breast Cancer Wisconsin diagnostic dataset was loaded from
scikit-learn. A stratified 70/30 training/test split was created
with random state 42.

- Total samples: 569
- Training samples: 398
- Test samples: 171
- Input features: 30
- Logistic Regression: max_iter=1000, random_state=42.
- Random Forest: 100 estimators, random_state=42.
- Training time: median of five runs after one warm-up.
- Inference latency: median of 100 single-sample runs after warm-up.
- Model size: serialized joblib file size.
- Peak memory: sampled process RSS during training and inference.
- Memory sampling interval: approximately 1 ms.

## Environment

See results/versions.txt for Python and dependency versions.

The original requirements specified PyArrow 16.1.0, which
conflicts with MLflow 2.14.1. PyArrow 15.0.2 was used to satisfy
MLflow's dependency constraint. The original requirements were
preserved in requirements.original.txt.

Python 3.11.9 was used instead of the prescribed Python 3.11.8. All dependency checks passed successfully.

## Results

| model | accuracy | training_median_s | inference_median_ms | model_bytes | model_kb | training_peak_mb | inference_peak_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.9415 | 0.2166 | 0.0349 | 1055 | 1.0303 | 272.3320 | 272.4375 |
| RandomForest | 0.9357 | 0.0976 | 1.4428 | 290889 | 284.0713 | 274.4141 | 273.9609 |

## Deployment Budget Comparison

| model | platform | memory_limit_low_mb | memory_limit_high_mb | latency_limit_ms | size_limit_kb | memory_ok_at_max | latency_ok | size_ok | fits_budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | Cloud | 1024.0000 | 1024.0000 | 100 | 512000 | True | True | True | Yes |
| LogisticRegression | Edge | 256.0000 | 1024.0000 | 50 | 51200 | True | True | True | Only at higher memory capacity |
| LogisticRegression | Mobile | 64.0000 | 256.0000 | 20 | 10240 | False | True | True | No |
| LogisticRegression | TinyML | 0.2500 | 0.2500 | 10 | 100 | False | True | True | No |
| RandomForest | Cloud | 1024.0000 | 1024.0000 | 100 | 512000 | True | True | True | Yes |
| RandomForest | Edge | 256.0000 | 1024.0000 | 50 | 51200 | True | True | True | Only at higher memory capacity |
| RandomForest | Mobile | 64.0000 | 256.0000 | 20 | 10240 | False | True | True | No |
| RandomForest | TinyML | 0.2500 | 0.2500 | 10 | 100 | False | True | False | No |

Deployment suitability is estimated using measured desktop
inference RSS, latency and serialized model size. These results
do not establish native performance on mobile or embedded hardware.

Cloud is assessed at 1 GB, and Edge and Mobile are assessed against
both ends of their specified memory capacity ranges.

## Measurement Limitations

RSS includes the Python runtime, imported libraries, dataset and
other allocations within the benchmark process. Sampling can miss
brief memory peaks. Therefore, the measured values describe the
benchmark process rather than only the model's memory requirements.

## Training Warnings

LogisticRegression: 7 convergence warnings. The specified model configuration was preserved.

## Conclusions

1. Logistic Regression achieved 94.15% accuracy compared with 93.57% for Random Forest. It performed slightly better on this dataset.
2. Random Forest trained faster, but Logistic Regression had approximately 41 times lower inference latency and a 276 times smaller serialized model.
3. Both models satisfy the Cloud budget and can fit higher-memory Edge devices. Neither satisfies the Mobile or TinyML memory budgets under the measured Python runtime. Native deployment may produce different results.


