import copy
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchinfo import summary
from thop import profile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import MODELS

SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LR = 0.001

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / "results"
OUT.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(min(4, os.cpu_count() or 1))
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

set_seed()

print(f"Training device: {DEVICE}")
print(f"CPU threads: {torch.get_num_threads()}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

full_train = datasets.FashionMNIST(
    root=str(ROOT / "data"),
    train=True,
    download=True,
    transform=transform
)

test_set = datasets.FashionMNIST(
    root=str(ROOT / "data"),
    train=False,
    download=True,
    transform=transform
)

train_set, val_set = random_split(
    full_train,
    [55000, 5000],
    generator=torch.Generator().manual_seed(SEED)
)

np.savez(
    OUT / "split_indices.npz",
    train=np.array(train_set.indices),
    validation=np.array(val_set.indices)
)

val_loader = DataLoader(
    val_set, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_set, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

sample128, _ = next(iter(test_loader))
sample1 = sample128[:1]

criterion = nn.CrossEntropyLoss()

@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    count = 0
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)

        total_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)

    return total_loss / count, correct / count


@torch.inference_mode()
def benchmark(model, x, repeats):
    model.eval()
    model(x)

    values = []

    for _ in range(repeats):
        start = time.perf_counter_ns()
        model(x)
        values.append(
            (time.perf_counter_ns() - start) / 1e6
        )

    return float(np.median(values)), values


def thop_measure(model, x):
    try:
        model = copy.deepcopy(model).cpu().eval()
        macs, _ = profile(
            model, inputs=(x,), verbose=False
        )
        return float(macs), ""
    except Exception as exc:
        return np.nan, str(exc)


class AttentionProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            64, 4, batch_first=True
        )

    def forward(self, x):
        return self.attention(
            x, x, x, need_weights=False
        )[0]


# Representative hand-calculated FLOPs
hand_specs = [
    (
        "MLP",
        "Linear 784 to 256",
        "2 * 784 * 256",
        2 * 784 * 256,
        nn.Linear(784, 256),
        torch.zeros(1, 784)
    ),
    (
        "CNN",
        "First convolution",
        "2 * 3 * 3 * 1 * 16 * 28 * 28",
        2 * 3 * 3 * 1 * 16 * 28 * 28,
        nn.Conv2d(1, 16, 3, padding=1),
        torch.zeros(1, 1, 28, 28)
    ),
    (
        "Attention",
        "Multi-head self-attention",
        "2*16*64*192 + 2*16*16*64 + "
        "2*16*16*64 + 2*16*64*64",
        2*16*64*192 + 2*16*16*64
        + 2*16*16*64 + 2*16*64*64,
        AttentionProbe(),
        torch.zeros(1, 16, 64)
    )
]

flop_rows = []

for name, layer, formula, hand, module, x in hand_specs:
    macs, error = thop_measure(module, x)

    flop_rows.append({
        "model": name,
        "layer": layer,
        "formula": formula,
        "hand_flops": hand,
        "thop_reported_macs": macs,
        "thop_approx_flops": 2 * macs,
        "profiling_error": error
    })

flops_df = pd.DataFrame(flop_rows)
flops_df.to_csv(OUT / "flops_comparison.csv", index=False)

history = []
results = []
raw_timings = []

for name, factory in MODELS.items():

    print(f"\n=== TRAINING {name} ===", flush=True)

    set_seed()

    model = factory().to(DEVICE)

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        count = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            correct += (
                logits.argmax(1) == y
            ).sum().item()

            count += len(y)

        val_loss, val_accuracy = evaluate(
            model, val_loader, DEVICE
        )

        history.append({
            "model": name,
            "epoch": epoch,
            "train_loss": train_loss / count,
            "train_accuracy": correct / count,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy
        })

        print(
            f"{name} | Epoch {epoch}/{EPOCHS} | "
            f"loss={train_loss/count:.4f} | "
            f"val_acc={val_accuracy:.4f}",
            flush=True
        )

    test_loss, test_accuracy = evaluate(
        model, test_loader, DEVICE
    )

    model = model.cpu().eval()

    # Save final trained weights for future labs.
    torch.save({
        "architecture": name,
        "state_dict": model.state_dict(),
        "epochs": EPOCHS,
        "seed": SEED,
        "validation_accuracy": val_accuracy,
        "test_accuracy": test_accuracy
    }, OUT / f"{name.lower()}_checkpoint.pt")

    info = summary(
        model,
        input_size=(1, 1, 28, 28),
        device="cpu",
        mode="eval",
        verbose=0
    )

    (OUT / f"{name.lower()}_summary.txt").write_text(
        str(info), encoding="utf-8"
    )

    params = sum(
        p.numel() for p in model.parameters()
    )

    assert info.total_params == params

    macs, profiling_error = thop_measure(
        model, sample1
    )

    latency1, times1 = benchmark(
        model, sample1, 100
    )

    latency128, times128 = benchmark(
        model, sample128, 20
    )

    for batch, times in [
        (1, times1), (128, times128)
    ]:
        for i, value in enumerate(times, 1):
            raw_timings.append({
                "model": name,
                "batch_size": batch,
                "run": i,
                "latency_ms": value
            })

    results.append({
        "model": name,
        "parameters": params,
        "validation_accuracy": val_accuracy,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "thop_reported_macs": macs,
        "thop_approx_flops": macs * 2,
        "batch1_latency_ms": latency1,
        "batch128_latency_ms": latency128,
        "batch128_samples_per_second": (
            128000 / latency128
        ),
        "profiling_error": profiling_error
    })

    print(
        f"{name}: accuracy={test_accuracy:.4f}, "
        f"params={params}, "
        f"batch1={latency1:.4f} ms",
        flush=True
    )


df = pd.DataFrame(results)
history_df = pd.DataFrame(history)
timings_df = pd.DataFrame(raw_timings)

df.to_csv(
    OUT / "architecture_comparison.csv", index=False
)

history_df.to_csv(
    OUT / "training_history.csv", index=False
)

timings_df.to_csv(
    OUT / "raw_timings.csv", index=False
)

assert len(history_df) == 15
assert len(df) == 3
assert len(timings_df) == 360


# Accuracy against parameter count and latency
for column, xlabel, filename in [
    (
        "parameters",
        "Number of parameters",
        "accuracy_vs_parameters.png"
    ),
    (
        "batch1_latency_ms",
        "Batch 1 latency (ms)",
        "accuracy_vs_latency.png"
    ),
    (
        "batch128_latency_ms",
        "Batch 128 latency (ms)",
        "accuracy_vs_batch128_latency.png"
    )
]:
    fig, ax = plt.subplots(figsize=(7, 5))

    for _, row in df.iterrows():
        ax.scatter(
            row[column],
            row["test_accuracy"] * 100,
            s=100,
            label=row["model"]
        )

        ax.annotate(
            row["model"],
            (
                row[column],
                row["test_accuracy"] * 100
            ),
            xytext=(5, 6),
            textcoords="offset points"
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"Accuracy vs {xlabel}")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)


# Validation accuracy curves
fig, ax = plt.subplots(figsize=(8, 5))

for name in MODELS:
    subset = history_df[
        history_df["model"] == name
    ]

    ax.plot(
        subset["epoch"],
        subset["validation_accuracy"],
        marker="o",
        label=name
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation accuracy")
ax.set_title("Architecture training comparison")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUT / "validation_curves.png", dpi=180
)

plt.close(fig)


def markdown_table(data):
    lines = [
        "| " + " | ".join(data.columns) + " |",
        "| " + " | ".join(
            ["---"] * len(data.columns)
        ) + " |"
    ]

    for row in data.itertuples(
        index=False, name=None
    ):
        values = [
            f"{x:.6f}" if isinstance(x, float)
            else str(x)
            for x in row
        ]

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


best = df.loc[
    df["validation_accuracy"].idxmax()
]

fastest = df.loc[
    df["batch1_latency_ms"].idxmin()
]

smallest = df.loc[
    df["parameters"].idxmin()
]

# Identify non-dominated accuracy/parameter/latency choices.
pareto = []

for _, candidate in df.iterrows():
    dominated = (
        (df["test_accuracy"] >= candidate["test_accuracy"])
        & (df["parameters"] <= candidate["parameters"])
        & (df["batch1_latency_ms"] <= candidate["batch1_latency_ms"])
        & (
            (df["test_accuracy"] > candidate["test_accuracy"])
            | (df["parameters"] < candidate["parameters"])
            | (df["batch1_latency_ms"] < candidate["batch1_latency_ms"])
        )
    ).any()

    if not dominated:
        pareto.append(candidate["model"])


report = f"""# Lab 03: Architectures and Their Costs

## Goal

Compare MLP, CNN and attention architectures using
classification accuracy, parameter counts, computational
cost and inference latency.

## Method

Fashion-MNIST was normalized using mean 0.2860 and
standard deviation 0.3530.

- Training samples: 55,000.
- Validation samples: 5,000.
- Official test samples: 10,000.
- Random seed: 42.
- Batch size: 128.
- Optimizer: Adam.
- Learning rate: 0.001.
- Training duration: five epochs per architecture.
- Loss: cross-entropy.
- Training device: {DEVICE}.
- Inference measurement device: CPU.
- CPU threads: {torch.get_num_threads()}.

The training/validation split was identical for all models.
Test accuracy was measured after the fifth epoch.

## Architectures

MLP: Flatten -> Linear 256 -> ReLU -> Linear 128
-> ReLU -> Linear 10.

CNN: Conv 1 to 16 -> ReLU -> MaxPool2 -> Conv 16
to 32 -> ReLU -> MaxPool2 -> Flatten -> Linear 10.

Attention: 16 patches of 7 by 7 pixels, projection
to 64 dimensions, two Transformer encoder layers,
four attention heads, feedforward dimension 128,
mean pooling and a 10-class linear classifier.

Default Transformer dropout is 0.1 during training.
No positional embeddings were added because they were
not specified in the manual. Consequently, the attention
model with mean pooling is insensitive to patch order.

## Parameter Counts

The explicit architectures in the manual do not meet
its stated 100,000 to 150,000 parameter target.

The original architectures were preserved rather than
altered. Parameter counts were verified with torchinfo.

{markdown_table(df[["model", "parameters"]])}

Detailed layer summaries are stored in the results folder.

## Hand-Calculated FLOPs

One multiply-add is counted as two FLOPs.
Calculations are for a single image and exclude bias
addition and most elementwise operations.

### MLP: first linear layer

FLOPs = 2 * input features * output features

= 2 * 784 * 256

= 401,408 FLOPs.

### CNN: first convolution

FLOPs = 2 * K * K * Cin * Cout * Hout * Wout

= 2 * 3 * 3 * 1 * 16 * 28 * 28

= 225,792 FLOPs.

### Attention: one self-attention layer

Sequence length = 16, model dimension = 64.

- QKV projection: 2 * 16 * 64 * 192 = 393,216.
- Attention scores: 2 * 16 * 16 * 64 = 32,768.
- Weighted value aggregation: 2 * 16 * 16 * 64 = 32,768.
- Output projection: 2 * 16 * 64 * 64 = 131,072.

Total representative self-attention cost: 589,824 FLOPs.

This excludes softmax, normalization, residual additions
and the Transformer feedforward network.

## THOP Comparison

{markdown_table(flops_df)}

THOP reports operation counts conventionally interpreted
as MACs. Multiplying by two gives an approximate FLOP
comparison for multiply-accumulate operations.

THOP may omit fused attention operations and functional
matrix multiplications. A low or zero attention count
does not mean that attention requires no computation.
Hand calculations provide a reference for these costs.

## Results

{markdown_table(df)}

Whole-model THOP totals are profiler estimates, not
complete hardware instruction counts.

## Inference Timing

Each architecture was warmed up once per batch size.
Batch 1 used 100 measured repetitions and batch 128
used 20 repetitions. The median was reported.

Timing excludes data loading, preprocessing and
device transfers.

## Trade-off Plots

![Accuracy vs parameters](results/accuracy_vs_parameters.png)

![Accuracy vs latency](results/accuracy_vs_latency.png)

![Accuracy vs batch 128 latency](results/accuracy_vs_batch128_latency.png)

![Validation accuracy](results/validation_curves.png)

## Architecture Access Patterns

The MLP uses dense matrix multiplications and has a
large first weight matrix. Batching can improve reuse
of these weights.

The CNN shares filters across spatial locations and
exploits local image structure. Its convolution
operations can benefit from spatial data reuse and
optimized kernels.

The attention model forms relationships between image
patches. Query, key and value projections and attention
score matrices introduce additional computation and
intermediate storage. Attention score computation
scales quadratically with sequence length.

## Conclusions

1. The highest final validation accuracy was achieved
   by {best["model"]}, with validation accuracy
   {best["validation_accuracy"]:.4f} and test accuracy
   {best["test_accuracy"]:.4f}. This architecture is
   selected for Lab 06.

2. {smallest["model"]} used the fewest parameters
   ({int(smallest["parameters"]):,}), while
   {fastest["model"]} had the lowest batch-one
   inference latency
   ({fastest["batch1_latency_ms"]:.4f} ms).

3. The non-dominated accuracy, parameter count and
   latency choices were {", ".join(pareto)}.
   A deployment decision depends on the relative
   importance of accuracy, memory and latency.

## Environment

See results/versions.txt. The documented Lab 01
Python and PyArrow deviations apply here as well.
"""

(LAB / "report.md").write_text(
    report, encoding="utf-8"
)

(OUT / "best_model.txt").write_text(
    str(best["model"]), encoding="utf-8"
)

print("\n=== FLOPS COMPARISON ===")
print(flops_df.to_string(index=False))

print("\n=== ARCHITECTURE COMPARISON ===")
print(df.to_string(index=False))

print(f"\nSelected model for Lab 06: {best['model']}")

print("\n=== LAB 03 COMPLETED ===")
print(f"Results: {OUT}")
