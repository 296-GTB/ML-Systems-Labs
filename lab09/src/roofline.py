import time
import csv
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"

torch.manual_seed(42)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

def measure(operation):
    for _ in range(10):
        operation()

    times = []

    for _ in range(100):
        start = time.perf_counter()
        operation()
        times.append(time.perf_counter() - start)

    return float(np.median(times))

rows = []

print("=== MATRIX MULTIPLICATION ===")

with torch.inference_mode():
    for n in [128,256,512,1024,2048]:
        a = torch.randn(n,n)
        b = torch.randn(n,n)
        c = torch.empty(n,n)

        seconds = measure(lambda: torch.mm(a,b,out=c))

        flops = 2 * n**3
        gflops = flops / seconds / 1e9
        intensity = flops / (12 * n**2)

        rows.append([
            f"MatMul {n}",n,seconds,
            intensity,gflops
        ])

        print(
            f"{n}x{n}: {gflops:.2f} GFLOPS",
            flush=True
        )

    print("\n=== MEMORY BANDWIDTH ===")

    n = 16_000_000

    a = torch.randn(n)
    b = torch.randn(n)
    c = torch.empty(n)

    seconds = measure(lambda: torch.add(a,b,out=c))

    bandwidth = 12 * n / seconds / 1e9

    rows.append([
        "Element-wise add",n,seconds,
        1/12,n/seconds/1e9
    ])

    print(f"Memory bandwidth: {bandwidth:.2f} GB/s")

compute_peak = max(row[4] for row in rows[:-1])
ridge = compute_peak / bandwidth

print(f"Measured compute ceiling: {compute_peak:.2f} GFLOPS")
print(f"Estimated ridge point: {ridge:.2f} FLOP/byte")

with (RESULTS / "roofline_metrics.csv").open("w",newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "workload","size","seconds",
        "arithmetic_intensity","achieved_gflops",
        "estimated_bound"
    ])

    for row in rows:
        bound = "Memory" if row[3] < ridge else "Compute"
        writer.writerow(row + [bound])
        print(f"{row[0]}: {bound}-bound region")

with (RESULTS / "roofline_limits.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["compute_gflops","bandwidth_gbs","ridge_point"])
    writer.writerow([compute_peak,bandwidth,ridge])

x = np.logspace(-2,3,200)
y = np.minimum(compute_peak,bandwidth*x)

plt.figure(figsize=(9,6))
plt.loglog(x,y,label="Empirical roofline")

for row in rows:
    plt.scatter(row[3],row[4])
    plt.annotate(
        row[0],
        (row[3],row[4]),
        xytext=(5,5),
        textcoords="offset points",
        fontsize=8
    )

plt.xlabel("Arithmetic intensity (FLOP/byte)")
plt.ylabel("Performance (GFLOPS)")
plt.title("CPU Roofline Analysis")
plt.grid(True,which="both",alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "roofline.png",dpi=150)
plt.close()

print("\nSUCCESS: Roofline experiment completed.")
