import random
import time
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import psutil
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.exceptions import ConvergenceWarning

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results"
OUT.mkdir(parents=True, exist_ok=True)

X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=SEED
)

models = {
    "LogisticRegression": lambda: LogisticRegression(
        max_iter=1000,
        random_state=SEED
    ),
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=100,
        random_state=SEED
    )
}

process = psutil.Process()

def measure_peak_memory(fn):
    stop = threading.Event()
    readings = [process.memory_info().rss]

    def monitor():
        while not stop.is_set():
            readings.append(process.memory_info().rss)
            stop.wait(0.001)

    worker = threading.Thread(target=monitor)
    worker.start()

    try:
        fn()
    finally:
        readings.append(process.memory_info().rss)
        stop.set()
        worker.join()

    return max(readings) / (1024 ** 2)

rows = []
raw_timings = []
convergence_notes = []

for name, factory in models.items():
    print(f"\nRunning {name}...", flush=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)

        # One training warm-up.
        factory().fit(X_train, y_train)

        # Five measured training runs.
        training_times = []
        for run in range(5):
            model = factory()

            start = time.perf_counter()
            model.fit(X_train, y_train)
            elapsed = time.perf_counter() - start

            training_times.append(elapsed)

            raw_timings.append({
                "model": name,
                "phase": "training",
                "run": run + 1,
                "time_ms": elapsed * 1000
            })

        # Evaluate the trained model.
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        # Single-sample inference warm-up.
        sample = X_test[:1]
        model.predict(sample)

        # One hundred measured inference runs.
        inference_times = []

        for run in range(100):
            start = time.perf_counter_ns()
            model.predict(sample)
            elapsed = (time.perf_counter_ns() - start) / 1e6

            inference_times.append(elapsed)

            raw_timings.append({
                "model": name,
                "phase": "inference",
                "run": run + 1,
                "time_ms": elapsed
            })

        # Measure memory separately from timing.
        memory_model = factory()

        train_memory = measure_peak_memory(
            lambda: memory_model.fit(X_train, y_train)
        )

        def inference_workload():
            for _ in range(100):
                model.predict(sample)

        infer_memory = measure_peak_memory(
            inference_workload
        )

        # Store each model separately.
        model_dir = OUT / name
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / "model.joblib"

        joblib.dump(model, model_path)
        size_bytes = model_path.stat().st_size

        warning_count = sum(
            issubclass(w.category, ConvergenceWarning)
            for w in caught
        )

        if warning_count:
            convergence_notes.append(
                f"{name}: {warning_count} convergence warnings. "
                "The specified model configuration was preserved."
            )

    rows.append({
        "model": name,
        "accuracy": accuracy,
        "training_median_s": np.median(training_times),
        "inference_median_ms": np.median(inference_times),
        "model_bytes": size_bytes,
        "model_kb": size_bytes / 1024,
        "training_peak_mb": train_memory,
        "inference_peak_mb": infer_memory
    })

    print(f"Accuracy: {accuracy:.4f}", flush=True)

metrics = pd.DataFrame(rows)

metrics[["model", "accuracy"]].to_csv(
    OUT / "baseline_accuracy.csv",
    index=False,
    float_format="%.4f"
)

metrics.to_csv(
    OUT / "system_measurements.csv",
    index=False,
    float_format="%.6f"
)

pd.DataFrame(raw_timings).to_csv(
    OUT / "raw_timings.csv",
    index=False
)

# Deployment budgets use binary KB and MB.
# Cloud is evaluated at the minimum specified capacity of 1 GB.
# Edge and Mobile are evaluated at both ends of their ranges.
budgets = {
    "Cloud": (1024, 1024, 100, 500 * 1024),
    "Edge": (256, 1024, 50, 50 * 1024),
    "Mobile": (64, 256, 20, 10 * 1024),
    "TinyML": (0.25, 0.25, 10, 100)
}

deployment = []

for _, row in metrics.iterrows():
    for platform, (low, high, latency, size) in budgets.items():
        mem = row["inference_peak_mb"]
        latency_ok = row["inference_median_ms"] <= latency
        size_ok = row["model_kb"] <= size

        if not latency_ok or not size_ok or mem > high:
            fit = "No"
        elif mem <= low:
            fit = "Yes"
        else:
            fit = "Only at higher memory capacity"

        deployment.append({
            "model": row["model"],
            "platform": platform,
            "memory_limit_low_mb": low,
            "memory_limit_high_mb": high,
            "latency_limit_ms": latency,
            "size_limit_kb": size,
            "memory_ok_at_max": mem <= high,
            "latency_ok": latency_ok,
            "size_ok": size_ok,
            "fits_budget": fit
        })

deployment = pd.DataFrame(deployment)

deployment.to_csv(
    OUT / "deployment_fit.csv",
    index=False
)

def markdown_table(df):
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |"
    ]

    for row in df.itertuples(index=False, name=None):
        values = [
            f"{v:.4f}" if isinstance(v, float) else str(v)
            for v in row
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)

report = f"""# Lab 01: Environment and First System Measurements

## Goal

Establish a reproducible Python environment, train two baseline
classifiers, measure their system costs, and evaluate deployment
suitability for Cloud, Edge, Mobile and TinyML.

## Method

The Breast Cancer Wisconsin diagnostic dataset was loaded from
scikit-learn. A stratified 70/30 training/test split was created
with random state 42.

- Total samples: {len(X)}
- Training samples: {len(X_train)}
- Test samples: {len(X_test)}
- Input features: {X.shape[1]}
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

## Results

{markdown_table(metrics)}

## Deployment Budget Comparison

{markdown_table(deployment)}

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

{chr(10).join(convergence_notes) if convergence_notes else "No convergence warnings detected."}

## Conclusions

1. TODO: Compare model accuracy and explain which model performed better.
2. TODO: Compare latency, training cost and model size.
3. TODO: Explain the deployment-fit results and their limitations.
"""

(LAB / "report.md").write_text(report, encoding="utf-8")

print("\n=== SYSTEM MEASUREMENTS ===")
print(metrics.to_string(index=False))

print("\n=== DEPLOYMENT FIT ===")
print(
    deployment[["model", "platform", "fits_budget"]]
    .to_string(index=False)
)

print("\nLab 01 measurements completed.")
print(f"Results: {OUT}")
print(f"Report: {LAB / 'report.md'}")
