import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results"
OUT.mkdir(exist_ok=True)

# Dataset preparation
X, labels = load_digits(return_X_y=True)
X = X.astype(np.float64) / 16.0
Y = np.eye(10)[labels]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.30,
    stratify=labels,
    random_state=SEED
)

WIDTHS = [16, 64]
LEARNING_RATES = [0.001, 0.01, 0.1]
EPOCHS = 50
BATCH_SIZE = 32


class NeuralNetwork:

    def __init__(self, width):
        rng = np.random.default_rng(SEED)

        self.params = {
            "W1": rng.normal(0, 0.01, (64, width)),
            "b1": np.zeros(width),
            "W2": rng.normal(0, 0.01, (width, width)),
            "b2": np.zeros(width),
            "W3": rng.normal(0, 0.01, (width, 10)),
            "b3": np.zeros(10)
        }

    def forward(self, x):
        p = self.params

        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(0, z1)

        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(0, z2)

        z3 = a2 @ p["W3"] + p["b3"]

        shifted = z3 - z3.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)

        cache = (x, z1, a1, z2, a2, z3, probs)

        return probs, cache

    @staticmethod
    def loss(probs, y):
        return -np.mean(
            np.sum(y * np.log(np.clip(probs, 1e-15, 1)), axis=1)
        )

    def backward(self, cache, y):
        x, z1, a1, z2, a2, z3, probs = cache
        p = self.params

        dz3 = (probs - y) / len(x)

        dW3 = a2.T @ dz3
        db3 = dz3.sum(axis=0)

        dz2 = (dz3 @ p["W3"].T) * (z2 > 0)

        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)

        dz1 = (dz2 @ p["W2"].T) * (z1 > 0)

        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3
        }

    def update(self, gradients, lr):
        for name in self.params:
            self.params[name] -= lr * gradients[name]

    def accuracy(self, x, y):
        probs, _ = self.forward(x)

        return np.mean(
            probs.argmax(axis=1) == y.argmax(axis=1)
        )

    def parameter_count(self):
        return sum(p.size for p in self.params.values())


# Forward-pass and initial-loss checks
sanity_rows = []

for width in WIDTHS:
    net = NeuralNetwork(width)

    probs, _ = net.forward(X_train[:32])

    shape_ok = probs.shape == (32, 10)

    row_error = np.max(
        np.abs(probs.sum(axis=1) - 1)
    )

    initial_probs, _ = net.forward(X_train)
    initial_loss = net.loss(initial_probs, Y_train)

    assert shape_ok
    assert row_error < 1e-6
    assert abs(initial_loss - np.log(10)) < 0.01

    sanity_rows.append({
        "width": width,
        "output_shape": str(probs.shape),
        "max_probability_sum_error": row_error,
        "initial_loss": initial_loss,
        "expected_loss": np.log(10),
        "parameters": net.parameter_count()
    })

    print(
        f"Width {width}: initial loss={initial_loss:.6f}, "
        f"parameters={net.parameter_count()}"
    )

pd.DataFrame(sanity_rows).to_csv(
    OUT / "sanity_checks.csv", index=False
)


# Numerical gradient checking
gradient_rows = []

for width in WIDTHS:

    net = NeuralNetwork(width)
    rng = np.random.default_rng(SEED)

    xb = X_train[:32]
    yb = Y_train[:32]

    _, cache = net.forward(xb)
    analytical = net.backward(cache, yb)

    h = 1e-5
    passed = 0

    # Randomly select 10 weights across all three matrices.
    for name, count in [("W1", 4), ("W2", 3), ("W3", 3)]:

        weights = net.params[name]

        selected = rng.choice(
            weights.size,
            size=count,
            replace=False
        )

        for flat_index in selected:

            index = np.unravel_index(
                flat_index, weights.shape
            )

            original = weights[index]

            weights[index] = original + h
            _, cache_plus = net.forward(xb)

            weights[index] = original - h
            probs_minus, cache_minus = net.forward(xb)

            weights[index] = original

            # Stable evaluation of L(w+h) - L(w-h).
            # Algebraically equivalent to central differences
            # while avoiding cancellation of large loss values.
            delta = cache_plus[5] - cache_minus[5]

            loss_difference = np.mean(
                np.log1p(
                    np.sum(
                        probs_minus * np.expm1(delta),
                        axis=1
                    )
                ) - np.sum(yb * delta, axis=1)
            )

            numerical = loss_difference / (2 * h)
            analytic = analytical[name][index]

            relative_error = abs(
                analytic - numerical
            ) / max(
                1e-12,
                abs(analytic) + abs(numerical)
            )

            ok = relative_error < 1e-6
            passed += int(ok)

            gradient_rows.append({
                "width": width,
                "weight": name,
                "index": str(index),
                "analytical": analytic,
                "numerical": numerical,
                "relative_error": relative_error,
                "passed": ok
            })

    print(f"Gradient check W={width}: {passed}/10 passed")

gradients_df = pd.DataFrame(gradient_rows)

gradients_df.to_csv(
    OUT / "gradient_check.csv", index=False
)

for width in WIDTHS:
    count = gradients_df.loc[
        gradients_df["width"] == width, "passed"
    ].sum()

    if count < 9:
        raise RuntimeError(
            f"Gradient check failed for width {width}: {count}/10"
        )


# Train all six configurations
history = []
summary = []
timing_rows = []

for width in WIDTHS:

    for lr in LEARNING_RATES:

        net = NeuralNetwork(width)
        rng = np.random.default_rng(SEED)

        print(
            f"\nTraining width={width}, lr={lr}",
            flush=True
        )

        for epoch in range(1, EPOCHS + 1):

            order = rng.permutation(len(X_train))

            for start in range(0, len(order), BATCH_SIZE):

                batch = order[start:start + BATCH_SIZE]

                xb = X_train[batch]
                yb = Y_train[batch]

                probs, cache = net.forward(xb)
                grads = net.backward(cache, yb)

                net.update(grads, lr)

            train_probs, _ = net.forward(X_train)

            train_loss = net.loss(train_probs, Y_train)

            train_accuracy = np.mean(
                train_probs.argmax(axis=1)
                == Y_train.argmax(axis=1)
            )

            history.append({
                "width": width,
                "learning_rate": lr,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy
            })

            if epoch % 10 == 0:
                print(
                    f"Epoch {epoch:02d}/{EPOCHS} "
                    f"loss={train_loss:.6f}",
                    flush=True
                )

        test_accuracy = net.accuracy(X_test, Y_test)

        # Timing: one warm-up, then 100 repetitions.
        xb = X_train[:32]
        yb = Y_train[:32]

        _, cache = net.forward(xb)
        net.backward(cache, yb)

        forward_times = []
        backward_times = []

        for run in range(100):

            start = time.perf_counter_ns()
            _, cache = net.forward(xb)
            forward_ms = (
                time.perf_counter_ns() - start
            ) / 1e6

            start = time.perf_counter_ns()
            net.backward(cache, yb)
            backward_ms = (
                time.perf_counter_ns() - start
            ) / 1e6

            forward_times.append(forward_ms)
            backward_times.append(backward_ms)

            timing_rows.append({
                "width": width,
                "learning_rate": lr,
                "run": run + 1,
                "forward_ms": forward_ms,
                "backward_ms": backward_ms
            })

        summary.append({
            "width": width,
            "learning_rate": lr,
            "epochs": EPOCHS,
            "parameters": net.parameter_count(),
            "final_train_loss": train_loss,
            "test_accuracy": test_accuracy,
            "forward_median_ms": np.median(forward_times),
            "backward_median_ms": np.median(backward_times)
        })

        print(
            f"Final test accuracy: {test_accuracy:.4f}",
            flush=True
        )


history_df = pd.DataFrame(history)
summary_df = pd.DataFrame(summary)
timing_df = pd.DataFrame(timing_rows)

history_df.to_csv(
    OUT / "training_history.csv",
    index=False
)

summary_df.to_csv(
    OUT / "training_summary.csv",
    index=False,
    float_format="%.8f"
)

timing_df.to_csv(
    OUT / "raw_timings.csv",
    index=False
)

assert len(history_df) == 300
assert len(summary_df) == 6
assert len(timing_df) == 600


# Plot all six training loss curves
fig, axes = plt.subplots(
    1, 2, figsize=(12, 5), sharey=True
)

for ax, width in zip(axes, WIDTHS):

    for lr in LEARNING_RATES:

        subset = history_df[
            (history_df["width"] == width)
            & (history_df["learning_rate"] == lr)
        ]

        ax.plot(
            subset["epoch"],
            subset["train_loss"],
            label=f"Learning rate {lr}"
        )

    ax.set_title(f"Hidden width = {width}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend()
    ax.grid(alpha=0.25)

fig.suptitle("Training loss by width and learning rate")
fig.tight_layout()

fig.savefig(
    OUT / "loss_curves.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# Generate report using actual measured results
def markdown_table(df):

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(
            ["---"] * len(df.columns)
        ) + " |"
    ]

    for row in df.itertuples(index=False, name=None):

        values = [
            f"{v:.6f}" if isinstance(v, float) else str(v)
            for v in row
        ]

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


best = summary_df.loc[
    summary_df["test_accuracy"].idxmax()
]

gradient_summary = gradients_df.groupby("width").agg(
    passed=("passed", "sum"),
    checked=("passed", "count"),
    max_relative_error=("relative_error", "max")
).reset_index()

mean_forward = summary_df["forward_median_ms"].mean()
mean_backward = summary_df["backward_median_ms"].mean()

dominant = (
    "backward" if mean_backward > mean_forward
    else "forward"
)

width16 = summary_df[
    summary_df["width"] == 16
]["test_accuracy"].max()

width64 = summary_df[
    summary_df["width"] == 64
]["test_accuracy"].max()

report = f"""# Lab 02: A Neural Network from Scratch

## Goal

Implement and validate a two-hidden-layer neural network
using NumPy, compare learning rates and hidden widths,
and measure forward and backward execution costs.

## Method

The scikit-learn Digits dataset was loaded and input
features were divided by 16. Labels were one-hot encoded.

- Total samples: {len(X)}
- Training samples: {len(X_train)}
- Test samples: {len(X_test)}
- Stratified 70/30 split, random state 42.
- Hidden widths: 16 and 64.
- Learning rates: 0.001, 0.01 and 0.1.
- Mini-batch size: 32.
- Training duration: 50 epochs per configuration.
- Weights initialized from N(0, 0.01), standard deviation 0.01.
- Biases initialized to zero.
- Optimization: mini-batch gradient descent.

## Network Design

Architecture:

64 inputs -> W -> ReLU -> W -> ReLU -> 10 -> softmax

| Parameter | Width 16 | Width 64 |
| --- | --- | --- |
| W1 | 64 x 16 | 64 x 64 |
| b1 | 16 | 64 |
| W2 | 16 x 16 | 64 x 64 |
| b2 | 16 | 64 |
| W3 | 16 x 10 | 64 x 10 |
| b3 | 10 | 10 |
| Total parameters | 1482 | 8970 |

## Forward Propagation

Z1 = X W1 + b1

A1 = ReLU(Z1)

Z2 = A1 W2 + b2

A2 = ReLU(Z2)

Z3 = A2 W3 + b3

P = softmax(Z3)

Softmax converts output scores into probabilities.
Each output row contains ten probabilities summing to one.

## Cross-Entropy Loss

L = -(1/N) sum_i sum_k Y_ik log(P_ik)

For an initially uniform ten-class prediction, the
expected cross-entropy is ln(10), approximately 2.302585.

{markdown_table(pd.DataFrame(sanity_rows))}

## Backpropagation Derivation

For softmax combined with cross-entropy, the derivative
with respect to the output logits is:

dZ3 = (P - Y) / N

Applying the chain rule:

dW3 = transpose(A2) dZ3

db3 = sum_rows(dZ3)

dZ2 = (dZ3 transpose(W3)) * indicator(Z2 > 0)

dW2 = transpose(A1) dZ2

db2 = sum_rows(dZ2)

dZ1 = (dZ2 transpose(W2)) * indicator(Z1 > 0)

dW1 = transpose(X) dZ1

db1 = sum_rows(dZ1)

Each parameter is updated by subtracting its gradient
multiplied by the learning rate.

## Numerical Gradient Verification

Ten random weights were checked for each network width,
sampling from all three weight matrices.

Central difference:

g_num = (L(w+h) - L(w-h)) / (2h)

Step size: h = 0.00001.

The loss difference was evaluated using an algebraically
equivalent stable expression to reduce cancellation.

Relative error was calculated as the absolute difference
between analytical and numerical gradients divided by
the sum of their absolute magnitudes, with a small
denominator floor for numerical stability.

The required threshold is 0.000001, with at least
nine out of ten weights passing.

{markdown_table(gradient_summary)}

## Training Results

{markdown_table(summary_df)}

![Training loss curves](results/loss_curves.png)

Per-epoch results are stored in results/training_history.csv.

## Forward and Backward Timing

Timing was performed on CPU with a batch of 32 samples.
One warm-up and 100 measured repetitions were used
for each configuration. Median execution times are
reported in the training results table.

Average of configuration-level forward medians:
{mean_forward:.6f} ms.

Average of configuration-level backward medians:
{mean_backward:.6f} ms.

The {dominant} pass was slower on average.

The forward pass computes matrix products, activations
and softmax. The backward pass computes weight gradients
and propagates errors through transposed weight matrices.
These matrix multiplications account for much of the
computational work. Timing also depends on array sizes,
memory access and NumPy overhead.

## Environment

Library versions are recorded in results/versions.txt.
The environment deviations documented in Lab 01 also
apply to this experiment.

## Conclusions

1. The best observed test accuracy was
   {best["test_accuracy"]:.4f}, obtained with hidden width
   {int(best["width"])} and learning rate
   {best["learning_rate"]}. Learning rate affected the
   progress of training across the fixed 50-epoch budget.

2. The best accuracy for width 16 was {width16:.4f},
   while width 64 achieved {width64:.4f}. Increasing
   hidden width increases the parameter count and
   computational requirements, but the measured
   accuracy must be considered when selecting a model.

3. The {dominant} pass took longer on average in this
   experiment. The measurements illustrate how network
   width and matrix operations affect execution costs.
"""

(LAB / "report.md").write_text(
    report, encoding="utf-8"
)

print("\n=== GRADIENT CHECK ===")
print(gradient_summary.to_string(index=False))

print("\n=== TRAINING RESULTS ===")
print(summary_df.to_string(index=False))

print("\n=== LAB 02 COMPLETED ===")
print(f"Results: {OUT}")
print(f"Report: {LAB / 'report.md'}")
