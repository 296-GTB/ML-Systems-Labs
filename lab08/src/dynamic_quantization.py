import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)

supported = torch.backends.quantized.supported_engines
if "fbgemm" not in supported:
    raise RuntimeError(f"FBGEMM is unavailable. Supported engines: {supported}")
torch.backends.quantized.engine = "fbgemm"

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 768),
            nn.ReLU(), nn.Linear(768, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])
test_data = datasets.FashionMNIST(ROOT.parent / "lab07" / "data", train=False, download=False, transform=transform)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

baseline_path = ROOT.parent / "lab07" / "results" / "baseline_cnn.pt"
if not baseline_path.exists():
    raise FileNotFoundError(f"Missing baseline checkpoint: {baseline_path}")

float_model = CNN()
float_model.load_state_dict(torch.load(baseline_path, map_location="cpu", weights_only=True))
float_model.eval()

dynamic_model = torch.ao.quantization.quantize_dynamic(
    float_model, {nn.Linear}, dtype=torch.qint8
)
dynamic_model.eval()

def benchmark(model):
    correct = total = 0
    times = []
    with torch.inference_mode():
        for index, (images, labels) in enumerate(test_loader):
            logits = model(images)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

            if index < 5 or index >= 35:
                continue
            start = time.perf_counter()
            model(images)
            times.append((time.perf_counter() - start) * 1000 / images.size(0))

    times.sort()
    return correct / total, times[len(times) // 2]

# Save the dynamic model and measure actual serialized size.
quantized_path = RESULTS / "dynamic_int8_model.pt"
torch.save(dynamic_model, quantized_path)

baseline_size = baseline_path.stat().st_size
quantized_size = quantized_path.stat().st_size
# Baseline is loaded and benchmarked below.
# Reload baseline weights because the previous model was converted in place.
base_model = CNN().eval()
base_model.load_state_dict(torch.load(baseline_path, map_location="cpu", weights_only=True))
base_accuracy, base_latency = benchmark(base_model)
dynamic_accuracy, dynamic_latency = benchmark(dynamic_model)

rows = [
    {
        "model": "Baseline FP32",
        "backend": "not applicable",
        "test_accuracy": base_accuracy,
        "checkpoint_size_bytes": baseline_size,
        "median_cpu_latency_ms_per_image": base_latency
    },
    {
        "model": "Dynamic INT8 Linear",
        "backend": torch.backends.quantized.engine,
        "test_accuracy": dynamic_accuracy,
        "checkpoint_size_bytes": quantized_size,
        "median_cpu_latency_ms_per_image": dynamic_latency
    }
]

out = RESULTS / "dynamic_quantization.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

for row in rows:
    print(
        f"{row['model']} | backend={row['backend']} | "
        f"accuracy={row['test_accuracy']:.4f} | "
        f"size={row['checkpoint_size_bytes'] / 1024:.1f} KiB | "
        f"latency={row['median_cpu_latency_ms_per_image']:.4f} ms/image"
    )
print(f"Saved: {out}")

