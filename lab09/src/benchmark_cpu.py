import os
import time
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import datasets, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

class OversizedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1152,768),
            nn.ReLU(),
            nn.Linear(768,10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def load_model():
    model = OversizedCNN()
    checkpoint = torch.load(
        ROOT.parent / "lab07/results/baseline_cnn.pt",
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    return model.eval()

def load_inputs():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    data = datasets.FashionMNIST(
        ROOT.parent / "lab07/data",
        train=False,
        download=False,
        transform=transform
    )

    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(data), generator=generator)[:128]
    return torch.stack([data[int(i)][0] for i in indices])

@torch.inference_mode()
def benchmark(model, x, warmup=10, repeats=100):
    for _ in range(warmup):
        model(x)

    measurements = []

    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        measurements.append((time.perf_counter()-start)*1000)

    return np.array(measurements)

def save_csv(name, fields, rows):
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)

def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    model = load_model()
    inputs = load_inputs()

    print("=== SINGLE-SAMPLE LATENCY ===")

    with torch.inference_mode():
        start = time.perf_counter()
        model(inputs[:1])
        cold = (time.perf_counter()-start)*1000

    times = benchmark(model, inputs[:1])

    p50, p95, p99 = np.percentile(times, [50,95,99])

    print(f"Cold inference: {cold:.4f} ms")
    print(f"P50: {p50:.4f} ms")
    print(f"P95: {p95:.4f} ms")
    print(f"P99: {p99:.4f} ms")

    save_csv(
        "latency_metrics.csv",
        ["cold_ms","p50_ms","p95_ms","p99_ms"],
        [[cold,p50,p95,p99]]
    )

    save_csv(
        "latency_samples.csv",
        ["latency_ms"],
        [[t] for t in times]
    )

    plt.figure(figsize=(8,5))
    plt.hist(times,bins=20,edgecolor="black")
    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Frequency")
    plt.title("CNN single-sample latency")
    plt.tight_layout()
    plt.savefig(RESULTS / "latency_histogram.png",dpi=150)
    plt.close()

    print("\n=== BATCH THROUGHPUT ===")

    batch_rows = []

    for batch in [1,2,4,8,16,32,64,128]:
        times = benchmark(model,inputs[:batch])
        throughput = batch * 1000 / times.mean()

        batch_rows.append([
            batch,np.median(times),throughput
        ])

        print(
            f"Batch {batch}: {throughput:.2f} images/sec",
            flush=True
        )

    save_csv(
        "batch_throughput.csv",
        ["batch_size","median_batch_ms","images_per_second"],
        batch_rows
    )

    plt.figure(figsize=(8,5))
    plt.plot(
        [r[0] for r in batch_rows],
        [r[2] for r in batch_rows],
        marker="o"
    )
    plt.xscale("log",base=2)
    plt.xlabel("Batch size")
    plt.ylabel("Images per second")
    plt.title("Throughput scaling")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "batch_throughput.png",dpi=150)
    plt.close()

    print("\n=== CPU THREAD SCALING (BATCH 128) ===")

    thread_rows = []
    baseline = None

    for threads in sorted(set([1,2,4,8,os.cpu_count() or 1])):
        torch.set_num_threads(threads)
        times = benchmark(model,inputs)
        latency = float(np.median(times))

        if baseline is None:
            baseline = latency

        speedup = baseline / latency
        thread_rows.append([threads,latency,speedup,threads])

        print(
            f"Threads {threads}: {latency:.4f} ms | "
            f"Speedup {speedup:.2f}x",
            flush=True
        )

    save_csv(
        "thread_scaling.csv",
        ["threads","median_batch_ms","speedup","ideal_speedup"],
        thread_rows
    )

    plt.figure(figsize=(8,5))
    plt.plot(
        [r[0] for r in thread_rows],
        [r[2] for r in thread_rows],
        marker="o",label="Measured"
    )
    plt.plot(
        [r[0] for r in thread_rows],
        [r[3] for r in thread_rows],
        "--",label="Ideal linear"
    )
    plt.xlabel("CPU threads")
    plt.ylabel("Speedup")
    plt.title("CPU thread scaling")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "thread_scaling.png",dpi=150)
    plt.close()

    print("\nSUCCESS: CPU benchmarks completed.")

if __name__ == "__main__":
    main()
