import csv
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)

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
data_root = ROOT.parent / "lab07" / "data"
test_data = datasets.FashionMNIST(data_root, train=False, download=False, transform=transform)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

baseline_path = ROOT.parent / "lab07" / "results" / "baseline_cnn.pt"
model = CNN().eval()
model.load_state_dict(torch.load(baseline_path, map_location="cpu", weights_only=True))

onnx_path = RESULTS / "baseline_cnn.onnx"
dummy = torch.zeros(1, 1, 28, 28, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy,
    onnx_path,
    input_names=["images"],
    output_names=["logits"],
    dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
    do_constant_folding=True
)

onnx.checker.check_model(onnx.load(onnx_path))

options = ort.SessionOptions()
options.intra_op_num_threads = 6
options.inter_op_num_threads = 1
session = ort.InferenceSession(
    str(onnx_path),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

images, labels = next(iter(test_loader))
with torch.inference_mode():
    torch_logits = model(images).numpy()
onnx_logits = session.run(["logits"], {"images": images.numpy()})[0]
max_error = float(np.max(np.abs(torch_logits - onnx_logits)))

correct = total = 0
latencies = []
for index, (batch, batch_labels) in enumerate(test_loader):
    input_array = batch.numpy()
    start = time.perf_counter()
    logits = session.run(["logits"], {"images": input_array})[0]
    elapsed = (time.perf_counter() - start) * 1000 / len(batch)
    if index >= 5 and index < 35:
        latencies.append(elapsed)
    correct += int((logits.argmax(axis=1) == batch_labels.numpy()).sum())
    total += len(batch)

latencies.sort()
latency = latencies[len(latencies) // 2]
accuracy = correct / total
passed = max_error < 1e-4

row = {
    "model": "Baseline CNN ONNX FP32",
    "onnx_version": onnx.__version__,
    "onnxruntime_version": ort.__version__,
    "test_accuracy": accuracy,
    "max_absolute_output_error": max_error,
    "tolerance_1e-4_pass": passed,
    "onnx_size_bytes": onnx_path.stat().st_size,
    "median_cpu_latency_ms_per_image": latency
}
out = RESULTS / "onnx_export_metrics.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    writer.writeheader()
    writer.writerow(row)

print(f"ONNX checker: PASS")
print(f"Maximum absolute output error: {max_error:.8e}")
print(f"Agreement within 1e-4: {passed}")
print(f"Test accuracy: {accuracy:.4f}")
print(f"ONNX size: {onnx_path.stat().st_size / 1024:.1f} KiB")
print(f"ONNX Runtime CPU latency: {latency:.4f} ms/image")
print(f"Saved: {out}")
