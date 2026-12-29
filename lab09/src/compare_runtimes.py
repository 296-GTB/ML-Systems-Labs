import time
import csv

import numpy as np
import torch
import onnxruntime as ort

from benchmark_cpu import ROOT, RESULTS, load_model, load_inputs

torch.manual_seed(42)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

model = load_model()
inputs = load_inputs()[:1]
onnx_inputs = inputs.numpy()

options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(ROOT.parent / "lab08/results/baseline_cnn.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

@torch.inference_mode()
def pytorch_run():
    return model(inputs)

def onnx_run():
    return session.run(None, {input_name: onnx_inputs})

def measure(operation):
    for _ in range(10):
        operation()

    times = []

    for _ in range(100):
        start = time.perf_counter()
        operation()
        times.append((time.perf_counter()-start)*1000)

    return np.array(times)

rows = []

runtimes = [
    ("PyTorch",pytorch_run),
    ("ONNX Runtime",onnx_run)
]

print("=== RUNTIME COMPARISON ===")

for round_id in range(1,6):
    order = runtimes if round_id % 2 else runtimes[::-1]

    for name, operation in order:
        times = measure(operation)
        p50,p95,p99 = np.percentile(times,[50,95,99])

        rows.append([
            round_id,name,p50,p95,p99,
            1000/times.mean()
        ])

        print(
            f"Round {round_id} | {name} | "
            f"P50={p50:.4f} ms | "
            f"P95={p95:.4f} ms | "
            f"P99={p99:.4f} ms",
            flush=True
        )

with (RESULTS / "runtime_comparison.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "round","runtime","p50_ms","p95_ms",
        "p99_ms","images_per_second"
    ])
    writer.writerows(rows)

print("\n=== SUMMARY ===")

summary = []

for name,_ in runtimes:
    medians = np.array([r[2] for r in rows if r[1]==name])

    summary.append([
        name,np.median(medians),
        np.std(medians,ddof=1),
        medians.min(),medians.max()
    ])

    print(
        f"{name}: median={np.median(medians):.4f} ms | "
        f"SD={np.std(medians,ddof=1):.4f} ms | "
        f"range={medians.min():.4f}-{medians.max():.4f}"
    )

with (RESULTS / "runtime_summary.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "runtime","median_p50_ms","std_p50_ms",
        "min_p50_ms","max_p50_ms"
    ])
    writer.writerows(summary)

print(f"ONNX speedup: {summary[0][1]/summary[1][1]:.2f}x")
print("\nSUCCESS: Runtime comparison completed.")
