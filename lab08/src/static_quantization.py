import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)

if "fbgemm" not in torch.backends.quantized.supported_engines:
    raise RuntimeError(
        f"FBGEMM unavailable: {torch.backends.quantized.supported_engines}"
    )
torch.backends.quantized.engine = "fbgemm"

class QuantizedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 768),
            nn.ReLU(), nn.Linear(768, 10)
        )
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        return self.dequant(x)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])
data_root = ROOT.parent / "lab07" / "data"
train_data = datasets.FashionMNIST(data_root, train=True, download=False, transform=transform)
test_data = datasets.FashionMNIST(data_root, train=False, download=False, transform=transform)

# Deterministic random calibration sample of 500 training images.
generator = torch.Generator().manual_seed(42)
indices = torch.randperm(len(train_data), generator=generator)[:500].tolist()
calibration_loader = DataLoader(
    Subset(train_data, indices), batch_size=100, shuffle=False, num_workers=0
)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

baseline_path = ROOT.parent / "lab07" / "results" / "baseline_cnn.pt"
model = QuantizedCNN()
model.load_state_dict(torch.load(baseline_path, map_location="cpu", weights_only=True))
model.eval()

torch.ao.quantization.fuse_modules(
    model,
    [
        ["features.0", "features.1"],
        ["features.3", "features.4"],
        ["features.6", "features.7"],
        ["classifier.1", "classifier.2"]
    ],
    inplace=True
)

model.qconfig = torch.ao.quantization.get_default_qconfig("fbgemm")
prepared = torch.ao.quantization.prepare(model, inplace=False)

print("Calibrating on 500 randomly selected training images...", flush=True)
with torch.inference_mode():
    for images, _ in calibration_loader:
        prepared(images)

quantized = torch.ao.quantization.convert(prepared, inplace=False)
quantized.eval()

correct = total = 0
latencies = []
with torch.inference_mode():
    for index, (images, labels) in enumerate(test_loader):
        logits = quantized(images)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)

        if index < 5 or index >= 35:
            continue
        start = time.perf_counter()
        quantized(images)
        latencies.append((time.perf_counter() - start) * 1000 / images.size(0))

latencies.sort()
accuracy = correct / total
latency = latencies[len(latencies) // 2]

checkpoint = RESULTS / "static_int8_model.pt"
torch.save(quantized.state_dict(), checkpoint)

row = {
    "model": "Static INT8 CNN",
    "backend": torch.backends.quantized.engine,
    "calibration_images": 500,
    "test_accuracy": accuracy,
    "checkpoint_size_bytes": checkpoint.stat().st_size,
    "median_cpu_latency_ms_per_image": latency
}
out = RESULTS / "static_quantization.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    writer.writeheader()
    writer.writerow(row)

print(
    f"Static INT8 | backend={row['backend']} | accuracy={accuracy:.4f} | "
    f"size={checkpoint.stat().st_size / 1024:.1f} KiB | "
    f"latency={latency:.4f} ms/image"
)
print(f"Saved: {out}")
