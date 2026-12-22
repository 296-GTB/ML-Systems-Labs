import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)

class CNN(nn.Module):
    def __init__(self, channels=(32, 64, 128)):
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(c3 * 3 * 3, 768),
            nn.ReLU(), nn.Linear(768, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

class StudentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])
data_root = ROOT.parent / "lab07" / "data"
test_data = datasets.FashionMNIST(data_root, train=False, download=False, transform=transform)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

def read_rows(filename, folder=RESULTS):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def evaluate_latency(model):
    model.eval()
    correct = total = 0
    times = []
    with torch.inference_mode():
        for index, (images, labels) in enumerate(test_loader):
            logits = model(images)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
            if index < 5 or index >= 35:
                continue
            start = time.perf_counter()
            model(images)
            times.append((time.perf_counter() - start) * 1000 / len(images))
    times.sort()
    return correct / total, times[len(times) // 2]

# Start with the existing measured variants.
dynamic_rows = read_rows("dynamic_quantization.csv")
static_rows = read_rows("static_quantization.csv")
structured_rows = read_rows("structured_pruning.csv", ROOT.parent / "lab07" / "results")
distill_rows = read_rows("distillation_comparison.csv", ROOT.parent / "lab07" / "results")
onnx_rows = read_rows("onnx_export_metrics.csv")

baseline = next(r for r in dynamic_rows if r["model"] == "Baseline FP32")
dynamic = next(r for r in dynamic_rows if r["model"] == "Dynamic INT8 Linear")
static = static_rows[0]
pruned = next(r for r in structured_rows if float(r["filter_removal_rate"]) == 0.5)
distilled = next(r for r in distill_rows if r["model"] == "Distilled student")
onnx = onnx_rows[0]

rows = [
    {
        "variant": "Baseline FP32",
        "test_accuracy": float(baseline["test_accuracy"]),
        "checkpoint_size_bytes": int(baseline["checkpoint_size_bytes"]),
        "median_cpu_latency_ms_per_image": float(baseline["median_cpu_latency_ms_per_image"])
    },
    {
        "variant": "Structured pruned 50%",
        "test_accuracy": float(pruned["test_accuracy"]),
        "checkpoint_size_bytes": int(pruned["checkpoint_size_bytes"]),
        "median_cpu_latency_ms_per_image": float(pruned["median_cpu_latency_ms_per_image"])
    },
    {
        "variant": "Distilled student",
        "test_accuracy": float(distilled["test_accuracy"]),
        "checkpoint_size_bytes": int(distilled["checkpoint_size_bytes"]),
        "median_cpu_latency_ms_per_image": float(distilled["median_cpu_latency_ms_per_image"])
    },
    {
        "variant": "Dynamic INT8 baseline",
        "test_accuracy": float(dynamic["test_accuracy"]),
        "checkpoint_size_bytes": int(dynamic["checkpoint_size_bytes"]),
        "median_cpu_latency_ms_per_image": float(dynamic["median_cpu_latency_ms_per_image"])
    },
    {
        "variant": "Static INT8 baseline",
        "test_accuracy": float(static["test_accuracy"]),
        "checkpoint_size_bytes": int(static["checkpoint_size_bytes"]),
        "median_cpu_latency_ms_per_image": float(static["median_cpu_latency_ms_per_image"])
    },
    {
        "variant": "ONNX FP32",
        "test_accuracy": float(onnx["test_accuracy"]),
        "checkpoint_size_bytes": int(onnx["onnx_size_bytes"]),
        "median_cpu_latency_ms_per_image": float(onnx["median_cpu_latency_ms_per_image"])
    }
]

# Dynamic quantization of the structured-pruned model.
pruned_model = CNN((16, 32, 64))
pruned_path = ROOT.parent / "lab07" / "results" / "structured_filters_50pct.pt"
pruned_model.load_state_dict(torch.load(pruned_path, map_location="cpu", weights_only=True))
pruned_int8 = torch.ao.quantization.quantize_dynamic(
    pruned_model.eval(), {nn.Linear}, dtype=torch.qint8
)
pruned_int8_path = RESULTS / "pruned50_dynamic_int8.pt"
torch.save(pruned_int8, pruned_int8_path)
pruned_int8_accuracy, pruned_int8_latency = evaluate_latency(pruned_int8)

rows.append({
    "variant": "Pruned 50% + dynamic INT8",
    "test_accuracy": pruned_int8_accuracy,
    "checkpoint_size_bytes": pruned_int8_path.stat().st_size,
    "median_cpu_latency_ms_per_image": pruned_int8_latency
})

# Dynamic quantization of the distilled student.
student = StudentCNN()
student_path = ROOT.parent / "lab07" / "results" / "student_distilled.pt"
student.load_state_dict(torch.load(student_path, map_location="cpu", weights_only=True))
student_int8 = torch.ao.quantization.quantize_dynamic(
    student.eval(), {nn.Linear}, dtype=torch.qint8
)
student_int8_path = RESULTS / "distilled_dynamic_int8.pt"
torch.save(student_int8, student_int8_path)
student_int8_accuracy, student_int8_latency = evaluate_latency(student_int8)

rows.append({
    "variant": "Distilled student + dynamic INT8",
    "test_accuracy": student_int8_accuracy,
    "checkpoint_size_bytes": student_int8_path.stat().st_size,
    "median_cpu_latency_ms_per_image": student_int8_latency
})

out = RESULTS / "deployment_variants.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Bubble size represents checkpoint size; x and y show latency and accuracy.
fig, ax = plt.subplots(figsize=(10, 6))
sizes_kib = [r["checkpoint_size_bytes"] / 1024 for r in rows]
bubble_sizes = [max(45, size * 0.14) for size in sizes_kib]
ax.scatter(
    [r["median_cpu_latency_ms_per_image"] for r in rows],
    [r["test_accuracy"] for r in rows],
    s=bubble_sizes,
    alpha=0.65,
    edgecolors="black"
)
for row in rows:
    ax.annotate(
        row["variant"],
        (row["median_cpu_latency_ms_per_image"], row["test_accuracy"]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )
ax.set_xlabel("Median CPU latency (ms/image; lower is faster)")
ax.set_ylabel("Test accuracy (higher is better)")
ax.set_title("Deployment variants: accuracy, latency and checkpoint size")
ax.grid(True, alpha=0.3)
fig.tight_layout()
plot_path = RESULTS / "accuracy_latency_size.png"
fig.savefig(plot_path, dpi=180)
plt.close(fig)

platform_notes = """## Platform discussion

- **Cloud:** ONNX FP32 is a reasonable candidate for this CPU test because it retained baseline accuracy and measured faster here. Re-benchmark on the intended cloud runtime before selecting it.
- **Edge:** Static INT8 is a candidate on a supported CPU backend; it reduced size and latency in this run with a small accuracy change.
- **Mobile:** Dynamic or static quantization may fit a mobile runtime, but this experiment used FBGEMM on CPU, not an Android or iOS device. Device validation is still needed.
- **TinyML:** No variant has been validated for a microcontroller. The compact student is the smallest tested model, but memory, operator support and on-device latency still need measurement.
"""
report_path = ROOT / "deployment_comparison.md"
with report_path.open("w", encoding="utf-8") as f:
    f.write("# Lab 08 deployment comparison\\n\\n")
    f.write("Checkpoint sizes and latencies are from this CPU environment.\\n\\n")
    f.write("| Variant | Test accuracy | Checkpoint (KiB) | CPU latency (ms/image) |\\n")
    f.write("|---|---:|---:|---:|\\n")
    for row in rows:
        f.write(
            f"| {row['variant']} | {row['test_accuracy']:.4f} | "
            f"{row['checkpoint_size_bytes'] / 1024:.1f} | "
            f"{row['median_cpu_latency_ms_per_image']:.4f} |\\n"
        )
    f.write("\\n![Accuracy, latency and checkpoint size](results/accuracy_latency_size.png)\\n\\n")
    f.write(platform_notes)

print(f"Saved comparison CSV: {out}")
print(f"Saved plot: {plot_path}")
print(f"Saved comparison notes: {report_path}")
for row in rows:
    print(
        f"{row['variant']}: accuracy={row['test_accuracy']:.4f}, "
        f"size={row['checkpoint_size_bytes'] / 1024:.1f} KiB, "
        f"latency={row['median_cpu_latency_ms_per_image']:.4f} ms/image"
    )

