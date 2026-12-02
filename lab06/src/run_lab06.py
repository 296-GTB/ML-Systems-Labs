import gc
import sys
import time
import random
import threading
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import mlflow
import psutil

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import FashionMNIST

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / "results"

sys.path.insert(0, str(ROOT / "lab03" / "src"))
from models import MODELS


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dataset(raw, indices=None):
    x = raw.data

    y = raw.targets

    if indices is not None:
        x = x[indices]
        y = y[indices]

    x = x.unsqueeze(1).float().div_(255.0)
    x.sub_(0.2860).div_(0.3530)

    return TensorDataset(x, y.long())


def loader(dataset, batch, seed, shuffle=True, workers=0):

    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
        persistent_workers=workers > 0
    )


class MemoryMonitor:

    def __init__(self):
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.peak = 0

    def sample(self):
        while not self.stop.is_set():
            self.peak = max(
                self.peak,
                self.process.memory_info().rss
            )
            self.stop.wait(0.005)

    def __enter__(self):
        self.peak = self.process.memory_info().rss
        self.thread = threading.Thread(target=self.sample)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(
            self.peak,
            self.process.memory_info().rss
        )
        self.stop.set()
        self.thread.join()

    @property
    def mb(self):
        return self.peak / (1024 ** 2)


def train_epoch(
    model, dataset, optimizer, batch,
    epoch, seed, accumulation=1, profiling=False
):

    seed_all(seed + epoch)

    model.train()

    dl = loader(dataset, batch, seed + epoch)

    def scope(name):
        return (
            torch.profiler.record_function(name)
            if profiling else nullcontext()
        )

    loss_total = 0.0
    correct = 0
    count = 0

    optimizer.zero_grad(set_to_none=True)

    start = time.perf_counter()
    iterator = iter(dl)

    for i in range(len(dl)):

        with scope("data_loading"):
            x, y = next(iterator)

        if i % accumulation == 0:
            group_size = min(
                batch * accumulation,
                len(dataset) - i * batch
            )

        with scope("forward_pass"):
            logits = model(x)

            loss_sum = nn.functional.cross_entropy(
                logits, y, reduction="sum"
            )

        with scope("backward_pass"):
            (loss_sum / group_size).backward()

        if (
            (i + 1) % accumulation == 0
            or i + 1 == len(dl)
        ):

            with scope("optimizer_step"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        loss_total += loss_sum.item()

        correct += (
            logits.argmax(1) == y
        ).sum().item()

        count += len(y)

    seconds = time.perf_counter() - start

    return {
        "train_loss": loss_total / count,
        "train_accuracy": correct / count,
        "epoch_seconds": seconds,
        "throughput": count / seconds
    }


@torch.inference_mode()
def evaluate(model, dataset):

    model.eval()

    total = 0
    correct = 0
    loss = 0.0

    for x, y in DataLoader(dataset, batch_size=512):

        logits = model(x)

        loss += nn.functional.cross_entropy(
            logits, y, reduction="sum"
        ).item()

        correct += (
            logits.argmax(1) == y
        ).sum().item()

        total += len(y)

    return loss / total, correct / total


def make_optimizer(model, config, name):

    kwargs = config["optimizers"][name]

    if name == "Adam":
        return torch.optim.Adam(
            model.parameters(), **kwargs
        )

    return torch.optim.SGD(
        model.parameters(), **kwargs
    )


def make_scheduler(optimizer, config, name):

    if name is None:
        return None

    cls = getattr(torch.optim.lr_scheduler, name)

    return cls(
        optimizer,
        **config["schedulers"][name]
    )


def save_checkpoint(
    path, model, optimizer, scheduler,
    epoch, history, config
):

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": (
            scheduler.state_dict()
            if scheduler is not None else None
        ),
        "epoch": epoch,
        "history": history,
        "config": config
    }, path)


def run_training(
    config, train, val, test, name,
    batch, epochs, optimizer_name="Adam",
    scheduler_name=None, accumulation=1,
    resume=None
):

    seed = config["seed"]

    seed_all(seed)

    model = MODELS[config["model"]]()

    optimizer = make_optimizer(
        model, config, optimizer_name
    )

    scheduler = make_scheduler(
        optimizer, config, scheduler_name
    )

    directory = OUT / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)

    # Warm up one forward/backward pass without updating.
    x, y = train.tensors
    warm_x = x[:batch]
    warm_y = y[:batch]

    nn.functional.cross_entropy(
        model(warm_x), warm_y
    ).backward()

    optimizer.zero_grad(set_to_none=True)

    history = []
    first_epoch = 1

    if resume is not None:

        state = torch.load(
            resume, map_location="cpu"
        )

        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])

        if scheduler is not None:
            scheduler.load_state_dict(
                state["scheduler"]
            )

        history = state["history"].copy()
        first_epoch = state["epoch"] + 1

        print(
            f"Resuming {name} at epoch {first_epoch}",
            flush=True
        )

    print(f"\n=== {name} ===", flush=True)

    with mlflow.start_run(run_name=name):

        mlflow.log_params({
            "seed": seed,
            "model": config["model"],
            "batch_size": batch,
            "effective_batch": batch * accumulation,
            "epochs": epochs,
            "optimizer": optimizer_name,
            "scheduler": scheduler_name or "None",
            "accumulation_steps": accumulation,
            "learning_rate": config[
                "optimizers"
            ][optimizer_name]["lr"],
            "resumed": resume is not None
        })

        for epoch in range(first_epoch, epochs + 1):

            lr = optimizer.param_groups[0]["lr"]

            with MemoryMonitor() as memory:

                metrics = train_epoch(
                    model, train, optimizer,
                    batch, epoch, seed, accumulation
                )

            val_loss, val_acc = evaluate(
                model, val
            )

            metrics.update({
                "epoch": epoch,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc,
                "peak_memory_mb": memory.mb,
                "learning_rate": lr
            })

            if scheduler is not None:

                if scheduler_name == "ReduceLROnPlateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            history.append(metrics)

            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in metrics.items()
                    if key != "epoch"
                },
                step=epoch
            )

            print(
                f"{name} | {epoch}/{epochs} | "
                f"loss={metrics['train_loss']:.4f} | "
                f"val_acc={val_acc:.4f} | "
                f"samples/s={metrics['throughput']:.0f}",
                flush=True
            )

            pd.DataFrame(history).to_csv(
                directory / "history.csv", index=False
            )

            if epoch == config["checkpoint_epoch"]:

                save_checkpoint(
                    directory / "epoch3.pt",
                    model, optimizer, scheduler,
                    epoch, history, config
                )

        test_loss, test_accuracy = evaluate(
            model, test
        )

        df = pd.DataFrame(history)

        summary = {
            "run": name,
            "batch_size": batch,
            "effective_batch": batch * accumulation,
            "optimizer": optimizer_name,
            "scheduler": scheduler_name or "None",
            "epochs": epochs,
            "median_throughput": df[
                "throughput"
            ].median(),
            "peak_memory_mb": df[
                "peak_memory_mb"
            ].max(),
            "validation_accuracy": df.iloc[-1][
                "validation_accuracy"
            ],
            "test_accuracy": test_accuracy,
            "test_loss": test_loss
        }

        save_checkpoint(
            directory / "final.pt",
            model, optimizer, scheduler,
            epochs, history, config
        )

        pd.DataFrame([summary]).to_csv(
            directory / "summary.csv", index=False
        )

        mlflow.log_metric(
            "test_accuracy", test_accuracy
        )

        mlflow.log_metric(
            "test_loss", test_loss
        )

        mlflow.log_artifacts(str(directory))
        mlflow.log_artifact(str(LAB / "config.yaml"))

    return summary, df, model


def study_workers(config, train):

    rows = []
    raw = []

    for workers in config["worker_counts"]:

        dl = loader(
            train, config["batch_size"],
            config["seed"], workers=workers
        )

        start = time.perf_counter()

        iterator = iter(dl)
        next(iterator)

        startup = time.perf_counter() - start

        # Warm up one measurement window, then repeat five times.
        speeds = []

        for repeat in range(
            config["worker_repeats"] + 1
        ):

            iterator = iter(dl)

            start = time.perf_counter()
            count = 0

            for _ in range(config["worker_batches"]):

                x, y = next(iterator)
                count += len(y)

            seconds = time.perf_counter() - start

            if repeat > 0:

                throughput = count / seconds
                speeds.append(throughput)

                raw.append({
                    "num_workers": workers,
                    "repeat": repeat,
                    "samples": count,
                    "seconds": seconds,
                    "samples_per_second": throughput
                })

        rows.append({
            "num_workers": workers,
            "startup_seconds": startup,
            "median_samples_per_second": np.median(speeds)
        })

        print(
            f"Workers {workers}: "
            f"{np.median(speeds):.0f} samples/s",
            flush=True
        )

        del iterator, dl
        gc.collect()

    pd.DataFrame(raw).to_csv(
        OUT / "worker_raw_timings.csv",
        index=False
    )

    return pd.DataFrame(rows)


def plot_lines(histories, metric, ylabel, filename):

    fig, ax = plt.subplots(figsize=(9, 5))

    for name, df in histories.items():

        ax.plot(
            df["epoch"], df[metric],
            marker="o", label=name
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


def plot_values(x, y, xlabel, ylabel, filename):

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(x, y, marker="o")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


def table(df):

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(
            ["---"] * len(df.columns)
        ) + " |"
    ]

    for row in df.itertuples(index=False, name=None):

        lines.append(
            "| " + " | ".join(
                f"{v:.6g}" if isinstance(v, float)
                else str(v) for v in row
            ) + " |"
        )

    return "\n".join(lines)


def main():

    OUT.mkdir(exist_ok=True)

    config = yaml.safe_load(
        (LAB / "config.yaml").read_text(
            encoding="utf-8-sig"
        )
    )

    seed_all(config["seed"])
    torch.set_num_threads(config["cpu_threads"])

    mlflow.set_tracking_uri(
        (OUT / "mlruns").resolve().as_uri()
    )

    mlflow.set_experiment(
        "Lab06_Training_Pipelines"
    )

    selected = (
        ROOT / "lab03" / "results" / "best_model.txt"
    ).read_text().strip()

    assert selected == config["model"]

    print("Selected Lab 03 architecture:", selected)

    raw = FashionMNIST(
        ROOT / "data", train=True, download=True
    )

    raw_test = FashionMNIST(
        ROOT / "data", train=False, download=True
    )

    split = np.load(
        ROOT / "lab03" / "results" / "split_indices.npz"
    )

    train = make_dataset(raw, split["train"])
    val = make_dataset(raw, split["validation"])
    test = make_dataset(raw_test)

    assert len(train) == 55000
    assert len(val) == 5000
    assert len(test) == 10000

    del raw, raw_test

    # 1. Profile one full training epoch.
    print("\n=== PROFILING ===", flush=True)

    model = MODELS[selected]()
    optimizer = make_optimizer(model, config, "Adam")

    warm_x = train.tensors[0][:128]
    warm_y = train.tensors[1][:128]

    nn.functional.cross_entropy(
        model(warm_x), warm_y
    ).backward()

    optimizer.zero_grad(set_to_none=True)

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU
        ]
    ) as prof:

        train_epoch(
            model, train, optimizer, 128, 1,
            config["seed"], profiling=True
        )

    events = prof.key_averages()

    profile_rows = []

    names = [
        "data_loading",
        "forward_pass",
        "backward_pass",
        "optimizer_step"
    ]

    for event in events:

        if event.key in names:

            profile_rows.append({
                "phase": event.key,
                "cpu_time_ms": event.cpu_time_total / 1000
            })

    profile_df = pd.DataFrame(profile_rows)

    assert len(profile_df) == 4

    profile_df["share_percent"] = (
        100 * profile_df["cpu_time_ms"]
        / profile_df["cpu_time_ms"].sum()
    )

    profile_df.to_csv(
        OUT / "profile_breakdown.csv", index=False
    )

    (OUT / "profiler.txt").write_text(
        events.table(
            sort_by="cpu_time_total",
            row_limit=40
        ),
        encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        profile_df["phase"],
        profile_df["share_percent"]
    )

    ax.set_ylabel("Share of measured phase time (%)")
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(
        OUT / "profile_breakdown.png", dpi=160
    )
    plt.close(fig)

    del prof, events, model, optimizer
    gc.collect()

    print(profile_df.to_string(index=False))

    # 2. DataLoader worker-count study.
    print("\n=== WORKER STUDY ===", flush=True)

    workers_df = study_workers(config, train)

    workers_df.to_csv(
        OUT / "worker_study.csv", index=False
    )

    plot_values(
        workers_df["num_workers"],
        workers_df["median_samples_per_second"],
        "DataLoader workers",
        "Samples per second",
        "worker_study.png"
    )

    # 3. Five batch sizes, five epochs each.
    print("\n=== BATCH SIZE STUDY ===", flush=True)

    batch_rows = []
    batch_histories = {}

    for batch in config["batch_sizes"]:

        result, history, model = run_training(
            config, train, val, test,
            f"batch_{batch}",
            batch,
            config["batch_study_epochs"]
        )

        batch_rows.append(result)
        batch_histories[batch] = history

        pd.DataFrame(batch_rows).to_csv(
            OUT / "batch_study.csv", index=False
        )

    batch_df = pd.DataFrame(batch_rows)

    for column, ylabel, filename in [
        (
            "median_throughput",
            "Samples per second",
            "batch_throughput.png"
        ),
        (
            "peak_memory_mb",
            "Peak process RSS (MB)",
            "batch_memory.png"
        ),
        (
            "test_accuracy",
            "Test accuracy",
            "batch_accuracy.png"
        )
    ]:

        plot_values(
            batch_df["batch_size"],
            batch_df[column],
            "Batch size", ylabel, filename
        )

    # 4. All six optimizer/scheduler combinations.
    print("\n=== OPTIMIZER AND SCHEDULER STUDY ===",
          flush=True)

    schedule_rows = []
    schedule_histories = {}

    for opt in config["optimizers"]:

        for scheduler in config["schedulers"]:

            name = f"{opt}_{scheduler}"

            result, history, model = run_training(
                config, train, val, test,
                name,
                config["batch_size"],
                config["scheduler_study_epochs"],
                optimizer_name=opt,
                scheduler_name=scheduler
            )

            schedule_rows.append(result)
            schedule_histories[name] = history

            pd.DataFrame(schedule_rows).to_csv(
                OUT / "scheduler_study.csv",
                index=False
            )

    schedule_df = pd.DataFrame(schedule_rows)

    plot_lines(
        schedule_histories,
        "validation_accuracy",
        "Validation accuracy",
        "scheduler_accuracy.png"
    )

    plot_lines(
        schedule_histories,
        "learning_rate",
        "Learning rate",
        "scheduler_learning_rates.png"
    )

    # 5. Gradient accumulation.
    print("\n=== GRADIENT ACCUMULATION ===", flush=True)

    accum = config["accumulation"]

    accumulated, accumulated_history, accumulated_model = (
        run_training(
            config, train, val, test,
            "accumulation_64x4",
            accum["batch_size"],
            config["batch_study_epochs"],
            accumulation=accum["steps"]
        )
    )

    ordinary = batch_df[
        batch_df["batch_size"] == 256
    ].iloc[0].to_dict()

    accumulation_df = pd.DataFrame([
        ordinary, accumulated
    ])

    accumulation_df.to_csv(
        OUT / "accumulation_comparison.csv",
        index=False
    )

    plot_lines(
        {
            "Batch 256": batch_histories[256],
            "Batch 64 x 4": accumulated_history
        },
        "train_loss",
        "Training loss",
        "accumulation_comparison.png"
    )

    accuracy_difference = abs(
        ordinary["test_accuracy"]
        - accumulated["test_accuracy"]
    )

    # 6. Checkpoint interruption and recovery.
    print("\n=== CHECKPOINT RECOVERY ===", flush=True)

    resumed, resumed_history, resumed_model = (
        run_training(
            config, train, val, test,
            "resumed_batch128",
            128,
            config["batch_study_epochs"],
            resume=(
                OUT / "runs" / "batch_128" / "epoch3.pt"
            )
        )
    )

    baseline_state = torch.load(
        OUT / "runs" / "batch_128" / "final.pt",
        map_location="cpu"
    )["model"]

    parameter_error = max(
        (
            value - resumed_model.state_dict()[key]
        ).abs().max().item()
        for key, value in baseline_state.items()
    )

    uninterrupted = batch_histories[128]

    loss_difference = float(np.max(np.abs(
        uninterrupted["train_loss"].to_numpy()
        - resumed_history["train_loss"].to_numpy()
    )))

    recovery_df = pd.DataFrame([{
        "interrupted_after_epoch": 3,
        "resumed_from_epoch": 4,
        "final_epoch": 5,
        "max_parameter_abs_error": parameter_error,
        "max_training_loss_difference": loss_difference,
        "uninterrupted_test_accuracy": batch_df.loc[
            batch_df.batch_size == 128,
            "test_accuracy"
        ].iloc[0],
        "resumed_test_accuracy": resumed["test_accuracy"]
    }])

    recovery_df.to_csv(
        OUT / "checkpoint_recovery.csv",
        index=False
    )

    plot_lines(
        {
            "Uninterrupted": uninterrupted,
            "Resumed after epoch 3": resumed_history
        },
        "train_loss",
        "Training loss",
        "checkpoint_recovery.png"
    )

    # 7. Store aggregate evidence in MLflow.
    with mlflow.start_run(run_name="Aggregate_evidence"):

        mlflow.log_artifact(str(LAB / "config.yaml"))

        for path in OUT.iterdir():

            if path.is_file():
                mlflow.log_artifact(str(path))

    # 8. Generate report.
    best_batch = batch_df.loc[
        batch_df["validation_accuracy"].idxmax()
    ]

    best_schedule = schedule_df.loc[
        schedule_df["validation_accuracy"].idxmax()
    ]

    fastest_workers = workers_df.loc[
        workers_df[
            "median_samples_per_second"
        ].idxmax()
    ]

    bottleneck = profile_df.loc[
        profile_df["share_percent"].idxmax()
    ]

    report = f"""# Lab 06: Training Pipelines and Project Proposal

## Goal

Build a reproducible YAML-driven CNN training pipeline,
profile training costs, compare system configurations
and demonstrate checkpoint recovery.

## Method

The CNN selected by validation accuracy in Lab 03
was reused as the architecture. Experiments start from
fresh, reproducibly initialized weights for fair comparison.

Fashion-MNIST, with the original 55,000/5,000/10,000
train/validation/test split, was reused.

Images were normalized once and stored in memory.
All experiments used the full training split.

The YAML configuration controls random seed, batch sizes,
learning rates, optimizers, schedulers and epoch budgets.

Training was performed on CPU using four threads.
MLflow records parameters, per-epoch metrics and artifacts.

## Profiling

One complete training epoch was profiled using
torch.profiler and named CPU timing regions.

{table(profile_df)}

The largest measured phase was {bottleneck["phase"]},
accounting for {bottleneck["share_percent"]:.2f}%
of the four measured regions.

These percentages exclude unlabelled Python operations
and profiler overhead outside the named regions.

![Profiling](results/profile_breakdown.png)

## DataLoader Worker Study

Worker counts 0, 1, 2, 4 and 8 were evaluated.
One warm-up window and five measured windows of
32 batches were used per worker configuration.
Worker startup was recorded separately.

{table(workers_df)}

The fastest measured worker configuration was
{int(fastest_workers["num_workers"])} workers.

This benchmark measures loading pre-normalized,
in-memory tensors rather than disk decoding or
expensive image augmentation.

![Workers](results/worker_study.png)

## Batch Size Study

Each configuration trained for five epochs.
One forward/backward warm-up preceded training.
Throughput is the median across five epochs.
Peak memory is sampled process RSS during training
and includes the in-memory dataset and Python runtime.

{table(batch_df)}

![Throughput](results/batch_throughput.png)

![Memory](results/batch_memory.png)

![Accuracy](results/batch_accuracy.png)

## Optimizer and Scheduler Study

SGD with momentum and Adam were each compared using
StepLR, CosineAnnealingLR and ReduceLROnPlateau under
equal ten-epoch budgets.

Adam started at 0.001 and SGD at 0.01.
SGD momentum was 0.9. ReduceLROnPlateau monitored
validation loss. Configuration details are in config.yaml.

{table(schedule_df)}

![Scheduler accuracy](results/scheduler_accuracy.png)

![Learning rates](results/scheduler_learning_rates.png)

## Gradient Accumulation

Four mini-batches of 64 samples were accumulated
to emulate a batch of 256. Gradients were scaled
by the actual number of samples in each accumulation
window, including the final partial window.

{table(accumulation_df)}

Absolute test accuracy difference:
{accuracy_difference:.8f}.

![Gradient accumulation](results/accumulation_comparison.png)

## Checkpoint Recovery

Model parameters, optimizer state, epoch, configuration
and training history were saved after epoch 3.
The checkpoint was loaded into a new training session
and training continued from epoch 4.

{table(recovery_df)}

![Checkpoint recovery](results/checkpoint_recovery.png)

## MLflow Tracking

The experiment is stored locally in results/mlruns.
Individual runs include parameter configurations,
metrics, learning rates, histories and checkpoints.

Run from repository root:

    .venv/Scripts/python.exe lab06/src/run_lab06.py

## Conclusions

1. The main profiled training phase was
   {bottleneck["phase"]}. The worker study demonstrates
   that additional workers are not automatically faster,
   particularly for an in-memory dataset.

2. Batch size {int(best_batch["batch_size"])} achieved
   the highest validation accuracy in the batch study.
   The best optimizer/scheduler combination by validation
   accuracy was {best_schedule["run"]}. Batch selection
   must also account for throughput and memory.

3. Gradient accumulation produced a test accuracy
   difference of {accuracy_difference:.8f} compared with
   batch 256. Checkpoint recovery produced a maximum
   parameter difference of {parameter_error:.8g},
   demonstrating the measured reproducibility of
   interrupted training.

## Environment

See results/versions.txt. The documented Python and
PyArrow version deviations from Lab 01 also apply.
"""

    (LAB / "report.md").write_text(
        report, encoding="utf-8"
    )

    identity = "\n".join(
        line for line in
        (ROOT / "README.md").read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.startswith(("Student:", "Student ID:"))
    )

    proposal = f"""# Individual Project Proposal

## Resource-Efficient Clothing Image Classification

{identity}

## Problem

Develop a compact image classifier capable of recognizing
ten clothing categories with limited deployment resources.

## Dataset

Fashion-MNIST contains 70,000 grayscale clothing images
of size 28 by 28 pixels. The official training data will
be divided into 55,000 training and 5,000 validation
images, with the separate 10,000-image test set retained.

## Baseline and Success Metrics

The CNN architecture from Lab 03 will be the baseline.
Primary quality metric: classification accuracy.

Target validation accuracy: at least 89%.
Test accuracy will be reported on the held-out test set.

## Deployment Constraints

- CPU-based edge inference.
- Batch-one median inference latency: at most 50 ms.
- Serialized model size: at most 5 MB.

## Planned Optimization

Evaluate post-training quantization and compare the
optimized model with the floating-point baseline.
Record accuracy, model size and median inference latency.

Additional pruning or distillation may be considered
if they provide measurable improvements.

## Evaluation

Use a fixed dataset split and reproducible random seeds.
Report accuracy and system measurements under a
consistent hardware and benchmarking protocol.

## Status

Proposal prepared for instructor review and approval.
"""

    (LAB / "project_proposal.md").write_text(
        proposal, encoding="utf-8"
    )

    print("\n=== PROFILE BREAKDOWN ===")
    print(profile_df.to_string(index=False))

    print("\n=== WORKER STUDY ===")
    print(workers_df.to_string(index=False))

    print("\n=== BATCH SIZE STUDY ===")
    print(batch_df.to_string(index=False))

    print("\n=== OPTIMIZER AND SCHEDULER STUDY ===")
    print(schedule_df.to_string(index=False))

    print("\n=== GRADIENT ACCUMULATION ===")
    print(accumulation_df.to_string(index=False))

    print("\n=== CHECKPOINT RECOVERY ===")
    print(recovery_df.to_string(index=False))

    print("\n=== LAB 06 COMPLETED ===")


if __name__ == "__main__":
    main()
