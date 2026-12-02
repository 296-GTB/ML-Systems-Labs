import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from autograd_engine import Value

SEED = 42
EPOCHS = 15
BATCH = 32
LR = 0.2
RUNS = 5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(1)

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results"
OUT.mkdir(exist_ok=True)

# Gradient verification
rng = np.random.default_rng(SEED)

arrays = [
    rng.normal(size=10)
    for _ in range(3)
]

a, b, c = [
    [Value(x) for x in arr]
    for arr in arrays
]

result = sum(
    ((x * y + z) ** 2).relu()
    for x, y, z in zip(a, b, c)
)

result.backward()

ta, tb, tc = [
    torch.tensor(
        arr, dtype=torch.float64,
        requires_grad=True
    )
    for arr in arrays
]

reference = ((ta * tb + tc) ** 2).relu().sum()
reference.backward()

def objective(values):
    aa, bb, cc = values
    return np.maximum(
        (aa * bb + cc) ** 2, 0
    ).sum()

gradient_rows = []
h = 1e-5

for j, (name, nodes, tensor) in enumerate(
    zip(["a", "b", "c"], [a, b, c], [ta, tb, tc])
):
    for i, node in enumerate(nodes):

        plus = [x.copy() for x in arrays]
        minus = [x.copy() for x in arrays]

        plus[j][i] += h
        minus[j][i] -= h

        numerical = (
            objective(plus) - objective(minus)
        ) / (2 * h)

        torch_grad = tensor.grad[i].item()

        gradient_rows.append({
            "variable": name,
            "index": i,
            "custom_gradient": node.grad,
            "torch_gradient": torch_grad,
            "numerical_gradient": numerical,
            "torch_abs_error": abs(
                node.grad - torch_grad
            ),
            "numerical_abs_error": abs(
                node.grad - numerical
            )
        })

gradient_df = pd.DataFrame(gradient_rows)

gradient_df.to_csv(
    OUT / "gradient_check.csv", index=False
)

torch_error = gradient_df["torch_abs_error"].max()
numeric_error = gradient_df["numerical_abs_error"].max()

assert torch_error < 1e-6
assert numeric_error < 1e-6

assert abs(result.data - reference.item()) < 1e-10

# Check gradient accumulation through shared nodes.
x = Value(3)
y = x * x + x
y.backward()

assert abs(x.grad - 7) < 1e-12

# Check inactive ReLU.
x = Value(-2)
x.relu().backward()

assert x.grad == 0

print("=== GRADIENT VERIFICATION ===")
print(f"PyTorch maximum error: {torch_error:.12e}")
print(f"Numerical maximum error: {numeric_error:.12e}")
print("Shared-node accumulation: PASS")
print("Inactive ReLU: PASS")

# Dataset
X, y = make_moons(
    n_samples=1000,
    noise=0.1,
    random_state=SEED
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=SEED
)

class ScalarMLP:

    def __init__(self, initial):
        self.w1 = [
            [Value(v) for v in row]
            for row in initial[0]
        ]

        self.b1 = [
            Value(v) for v in initial[1]
        ]

        self.w2 = [
            Value(v) for v in initial[2]
        ]

        self.b2 = Value(initial[3])

    def parameters(self):
        return (
            [v for row in self.w1 for v in row]
            + self.b1 + self.w2 + [self.b2]
        )

    def forward(self, x):
        hidden = [
            (
                x[0] * self.w1[0][j]
                + x[1] * self.w1[1][j]
                + self.b1[j]
            ).relu()
            for j in range(8)
        ]

        z = sum(
            h * w for h, w in zip(hidden, self.w2)
        ) + self.b2

        return z.sigmoid()


class TorchMLP(nn.Module):

    def __init__(self, initial):
        super().__init__()

        self.w1 = nn.Parameter(
            torch.tensor(initial[0], dtype=torch.float64)
        )

        self.b1 = nn.Parameter(
            torch.tensor(initial[1], dtype=torch.float64)
        )

        self.w2 = nn.Parameter(
            torch.tensor(initial[2], dtype=torch.float64)
        )

        self.b2 = nn.Parameter(
            torch.tensor(initial[3], dtype=torch.float64)
        )

    def forward(self, x):
        hidden = torch.relu(x @ self.w1 + self.b1)
        return torch.sigmoid(
            hidden @ self.w2 + self.b2
        )


def setup(seed):
    rng = np.random.default_rng(seed)

    initial = [
        rng.normal(0, 0.3, (2, 8)),
        np.zeros(8),
        rng.normal(0, 0.3, 8),
        0.0
    ]

    orders = [
        rng.permutation(len(X_train))
        for _ in range(EPOCHS)
    ]

    return initial, orders


def train(engine, seed):

    initial, orders = setup(seed)
    losses = []

    if engine == "Scalar":
        model = ScalarMLP(initial)
    else:
        model = TorchMLP(initial)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=LR
        )

    xt = torch.tensor(
        X_train, dtype=torch.float64
    )

    yt = torch.tensor(
        y_train, dtype=torch.float64
    )

    start = time.perf_counter()

    for order in orders:

        epoch_loss = 0.0

        for offset in range(0, len(order), BATCH):

            idx = order[offset:offset + BATCH]

            if engine == "Scalar":

                sample_losses = []

                for i in idx:

                    p = model.forward(X_train[i])
                    target = float(y_train[i])

                    loss = -(
                        target * p.log()
                        + (1 - target) * (1 - p).log()
                    )

                    sample_losses.append(loss)

                loss = sum(sample_losses) / len(idx)
                loss.backward()

                for param in model.parameters():
                    param.data -= LR * param.grad

                epoch_loss += loss.data * len(idx)

            else:
                optimizer.zero_grad(set_to_none=True)

                p = model(xt[idx])

                loss = nn.functional.binary_cross_entropy(
                    p, yt[idx]
                )

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(idx)

        losses.append(epoch_loss / len(X_train))

    elapsed = time.perf_counter() - start

    if engine == "Scalar":
        predictions = np.array([
            model.forward(row).data
            for row in X_test
        ])
    else:
        with torch.no_grad():
            predictions = model(
                torch.tensor(
                    X_test, dtype=torch.float64
                )
            ).numpy()

    accuracy = np.mean(
        (predictions >= 0.5) == y_test
    )

    return elapsed, accuracy, losses, model, predictions


# One full warm-up run for each engine.
print("\nWarming up both training engines...", flush=True)

train("Scalar", SEED)
train("PyTorch", SEED)

training_rows = []
history = []
agreement_rows = []

for run in range(RUNS):

    seed = SEED + run

    outputs = {}

    for engine in ["Scalar", "PyTorch"]:

        elapsed, accuracy, losses, model, predictions = train(
            engine, seed
        )

        outputs[engine] = predictions

        training_rows.append({
            "engine": engine,
            "run": run + 1,
            "seed": seed,
            "training_seconds": elapsed,
            "test_accuracy": accuracy,
            "final_loss": losses[-1]
        })

        for epoch, loss in enumerate(losses, 1):
            history.append({
                "engine": engine,
                "run": run + 1,
                "epoch": epoch,
                "loss": loss
            })

        print(
            f"{engine} | run {run+1}/5 | "
            f"time={elapsed:.4f}s | "
            f"accuracy={accuracy:.4f}",
            flush=True
        )

        if engine == "PyTorch":
            trained_model = model

    prediction_error = np.max(
        np.abs(outputs["Scalar"] - outputs["PyTorch"])
    )

    agreement_rows.append({
        "run": run + 1,
        "max_prediction_abs_error": prediction_error
    })

training_df = pd.DataFrame(training_rows)

training_df.to_csv(
    OUT / "training_runs.csv", index=False
)

pd.DataFrame(agreement_rows).to_csv(
    OUT / "engine_agreement.csv", index=False
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    OUT / "training_history.csv", index=False
)

training_summary = training_df.groupby(
    "engine"
).agg(
    median_training_s=("training_seconds", "median"),
    median_accuracy=("test_accuracy", "median"),
    median_final_loss=("final_loss", "median")
).reset_index()

training_summary.to_csv(
    OUT / "training_summary.csv", index=False
)

fig, ax = plt.subplots(figsize=(8, 5))

for engine in ["Scalar", "PyTorch"]:

    subset = history_df[
        (history_df["engine"] == engine)
        & (history_df["run"] == 1)
    ]

    ax.plot(
        subset["epoch"], subset["loss"],
        label=engine
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Binary cross-entropy")
ax.set_title("Scalar AD versus PyTorch")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(OUT / "loss_curves.png", dpi=180)
plt.close(fig)

# Eager versus traced execution
trained_model.eval()

example = torch.tensor(
    X_test[:32], dtype=torch.float64
)

traced = torch.jit.trace(trained_model, example)

(OUT / "traced_graph.txt").write_text(
    str(traced.inlined_graph),
    encoding="utf-8"
)

with torch.no_grad():

    trace_error = (
        trained_model(example) - traced(example)
    ).abs().max().item()

assert trace_error < 1e-10

timings = []

@torch.inference_mode()
def benchmark(name, fn, repetitions=100):

    fn()

    values = []

    for run in range(repetitions):

        start = time.perf_counter_ns()
        fn()

        elapsed = (
            time.perf_counter_ns() - start
        ) / 1e6

        values.append(elapsed)

        timings.append({
            "operation": name,
            "run": run + 1,
            "latency_ms": elapsed
        })

    return float(np.median(values))


execution = []

for size in [1, 32, 128]:

    sample = torch.tensor(
        X_test[:size], dtype=torch.float64
    )

    eager_ms = benchmark(
        f"eager_batch_{size}",
        lambda: trained_model(sample)
    )

    traced_ms = benchmark(
        f"traced_batch_{size}",
        lambda: traced(sample)
    )

    execution.append({
        "batch_size": size,
        "eager_ms": eager_ms,
        "traced_ms": traced_ms,
        "eager_over_traced": eager_ms / traced_ms
    })

execution_df = pd.DataFrame(execution)

execution_df.to_csv(
    OUT / "execution_comparison.csv", index=False
)

# Tensor layout comparison
torch.manual_seed(SEED)

base = torch.randn(
    512, 512, dtype=torch.float64
)

noncontiguous = base.T
contiguous = noncontiguous.contiguous()

assert torch.equal(contiguous, noncontiguous)
assert contiguous.is_contiguous()
assert not noncontiguous.is_contiguous()

layout_rows = []

for name, tensor in [
    ("contiguous", contiguous),
    ("noncontiguous", noncontiguous)
]:

    elapsed = benchmark(
        f"layout_{name}",
        lambda: (tensor * tensor).sum()
    )

    layout_rows.append({
        "layout": name,
        "shape": str(tuple(tensor.shape)),
        "dtype": str(tensor.dtype),
        "stride": str(tensor.stride()),
        "is_contiguous": tensor.is_contiguous(),
        "median_ms": elapsed
    })

layout_df = pd.DataFrame(layout_rows)

layout_df.to_csv(
    OUT / "tensor_layout.csv", index=False
)

pd.DataFrame(timings).to_csv(
    OUT / "raw_execution_timings.csv",
    index=False
)

torch.save(
    trained_model.state_dict(),
    OUT / "torch_model.pt"
)

def table(df):

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(
            ["---"] * len(df.columns)
        ) + " |"
    ]

    for row in df.itertuples(
        index=False, name=None
    ):

        lines.append(
            "| " + " | ".join(
                f"{v:.8g}" if isinstance(v, float)
                else str(v) for v in row
            ) + " |"
        )

    return "\n".join(lines)


scalar_time = training_summary.loc[
    training_summary.engine == "Scalar",
    "median_training_s"
].iloc[0]

torch_time = training_summary.loc[
    training_summary.engine == "PyTorch",
    "median_training_s"
].iloc[0]

speedup = scalar_time / torch_time

layout_ratio = (
    layout_df.iloc[1]["median_ms"]
    / layout_df.iloc[0]["median_ms"]
)

report = f"""# Lab 05: Frameworks and Automatic Differentiation

## Goal

Implement scalar reverse-mode automatic differentiation,
verify gradients, train a classifier and measure framework
execution and tensor layout costs.

## Method

The custom Value class stores scalar data, gradients,
parent nodes, operation names and local derivative rules.
Operations construct a dynamic computation graph.
Backward propagation uses reverse topological order
with gradient accumulation.

Implemented operations include addition, multiplication,
powers, ReLU, sigmoid and logarithm.

## Gradient Verification

The expression sum(ReLU((a*b+c)^2)) was evaluated using
the custom engine and PyTorch float64 autograd.

Numerical gradients used central differences with
step size 1e-5.

| Verification | Maximum absolute error |
| --- | ---: |
| PyTorch autograd | {torch_error:.12e} |
| Numerical differentiation | {numeric_error:.12e} |

Both errors are below the required 1e-6 threshold.
Shared-node gradient accumulation and inactive ReLU
were also verified successfully.

## Classifier Experiment

- Dataset: Two Moons, 1000 samples, noise 0.1, seed 42.
- Stratified 70/30 training/test split.
- Architecture: 2 -> 8 ReLU -> 1 sigmoid.
- Loss: binary cross-entropy.
- Optimization: SGD, learning rate 0.2.
- Mini-batch size: 32.
- Training: 15 epochs.
- CPU execution, float64, one PyTorch thread.
- One warm-up training run per engine.
- Five paired measured runs with seeds 42 to 46.
- Matching initial parameters and shuffled batches.

Training timings include forward propagation, backward
propagation, parameter updates and training-loop overhead.

{table(training_summary)}

Scalar-to-PyTorch training time ratio: {speedup:.4f}.

![Loss curves](results/loss_curves.png)

Prediction agreement is recorded in engine_agreement.csv.

## Eager and Traced Execution

TorchScript tracing was selected instead of torch.compile
for compatibility with the Windows environment.

The traced computation graph is saved in traced_graph.txt.
The maximum difference between eager and traced
outputs was {trace_error:.12e}.

Each configuration used a warm-up and 100 measured
inference repetitions. Median latency is reported.

{table(execution_df)}

Tracing records tensor operations and may reduce Python
dispatch overhead. Benefits depend on workload size,
operator cost and runtime optimizations.

## Tensor Layout

Two tensors with identical shape, dtype and numerical
values but different strides were compared.

The benchmark operation was elementwise squaring
followed by summation. The cost of making a contiguous
copy was excluded from the measurement.

{table(layout_df)}

Non-contiguous-to-contiguous latency ratio:
{layout_ratio:.4f}.

Non-contiguous tensors can reduce memory locality or
require copies for some operations. However, PyTorch
can optimize certain strided operations, so contiguous
storage is not guaranteed to be faster in every case.

## Conclusions

1. The custom automatic differentiation engine passed
   both analytical and numerical gradient verification,
   demonstrating correct reverse-mode differentiation
   and shared-node accumulation.

2. The scalar-to-PyTorch median training time ratio was
   {speedup:.4f}. PyTorch benefits from vectorized tensor
   operations rather than constructing separate Python
   objects for individual scalar operations.

3. The eager/traced benchmarks and tensor layout
   experiments show that runtime overhead, memory access
   and workload size influence execution latency.
   Optimization benefits should be measured rather than
   assumed.

## Environment

See results/versions.txt. The documented Python and
PyArrow version deviations from Lab 01 also apply.
"""

(LAB / "report.md").write_text(
    report, encoding="utf-8"
)

print("\n=== TRAINING COMPARISON ===")
print(training_summary.to_string(index=False))

print("\n=== EAGER VS TRACED ===")
print(execution_df.to_string(index=False))

print("\n=== TENSOR LAYOUT ===")
print(layout_df.to_string(index=False))

print(f"\nScalar/PyTorch time ratio: {speedup:.4f}")
print(f"Tracing output error: {trace_error:.12e}")

print("\n=== LAB 05 COMPLETED ===")
