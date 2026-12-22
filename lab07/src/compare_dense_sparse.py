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
test_data = datasets.FashionMNIST(ROOT / "data", train=False, download=False, transform=transform)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

baseline_path = RESULTS / "baseline_cnn.pt"
pruned_path = RESULTS / "global_95pct.pt"
if not baseline_path.exists() or not pruned_path.exists():
    raise FileNotFoundError("Expected baseline_cnn.pt and global_95pct.pt in lab07/results.")

baseline_state = torch.load(baseline_path, map_location="cpu", weights_only=True)
pruned_state = torch.load(pruned_path, map_location="cpu", weights_only=True)

# Store every prunable weight as a sparse COO tensor. Biases remain dense.
sparse_state = {}
for name, tensor in pruned_state.items():
    if name.endswith("weight") and tensor.ndim >= 2:
        sparse_state[name] = tensor.to_sparse().coalesce()
    else:
        sparse_state[name] = tensor

sparse_path = RESULTS / "global_95pct_sparse.pt"
torch.save(sparse_state, sparse_path)

baseline = CNN()
baseline.load_state_dict(baseline_state)
pruned_dense = CNN()
pruned_dense.load_state_dict(pruned_state)
baseline.eval()
pruned_dense.eval()

def predict_sparse_fc(images):
    # Convolution layers use standard dense CPU kernels.
    x = pruned_dense.features(images)
    x = torch.flatten(x, start_dim=1)
    x = torch.sparse.mm(sparse_state["classifier.1.weight"], x.T).T
    x = x + sparse_state["classifier.1.bias"]
    x = torch.relu(x)
    x = torch.sparse.mm(sparse_state["classifier.3.weight"], x.T).T
    return x + sparse_state["classifier.3.bias"]

def accuracy_and_latency(model, sparse_fc=False):
    correct = total = 0
    timings = []
    with torch.inference_mode():
        for index, (images, labels) in enumerate(test_loader):
            if sparse_fc:
                logits = predict_sparse_fc(images)
            else:
                logits = model(images)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

            if index >= 34:
                continue
            if index < 5:
                continue
            start = time.perf_counter()
            if sparse_fc:
                predict_sparse_fc(images)
            else:
                model(images)
            timings.append((time.perf_counter() - start) * 1000 / images.size(0))

    timings.sort()
    return correct / total, timings[len(timings) // 2]

rows = []
for name, model, use_sparse in [
    ("Baseline dense", baseline, False),
    ("95% pruned dense execution", pruned_dense, False),
    ("95% pruned sparse FC execution", pruned_dense, True)
]:
    acc, latency = accuracy_and_latency(model, use_sparse)
    row = {
        "execution": name,
        "test_accuracy": acc,
        "checkpoint_size_bytes": (
            baseline_path.stat().st_size if name == "Baseline dense"
            else sparse_path.stat().st_size if use_sparse
            else pruned_path.stat().st_size
        ),
        "median_cpu_latency_ms_per_image": latency
    }
    rows.append(row)
    print(
        f"{name}: accuracy={acc:.4f}, "
        f"size={row['checkpoint_size_bytes'] / 1024:.1f} KiB, "
        f"latency={latency:.4f} ms/image",
        flush=True
    )

out = RESULTS / "dense_sparse_comparison.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved comparison: {out}")
