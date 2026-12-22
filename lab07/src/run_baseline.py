import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(6)
device = torch.device("cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_data = datasets.FashionMNIST(DATA, train=True, download=True, transform=transform)
test_data = datasets.FashionMNIST(DATA, train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=256, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

class OversizedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 768),
            nn.ReLU(),
            nn.Linear(768, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = OversizedCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

parameter_count = sum(p.numel() for p in model.parameters())
print(f"Device: {device}")
print(f"Trainable parameters: {parameter_count:,}")
print("Training baseline CNN for 5 epochs...", flush=True)

start = time.perf_counter()
for epoch in range(5):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)

    print(
        f"Epoch {epoch + 1}/5 | loss={total_loss / total:.4f} "
        f"| train_accuracy={correct / total:.4f}",
        flush=True
    )
training_seconds = time.perf_counter() - start

model.eval()
correct = 0
total = 0
with torch.inference_mode():
    for images, labels in test_loader:
        logits = model(images.to(device))
        correct += (logits.argmax(1) == labels.to(device)).sum().item()
        total += labels.size(0)
test_accuracy = correct / total

latencies = []
with torch.inference_mode():
    for index, (images, _) in enumerate(test_loader):
        if index >= 25:
            break
        images = images.to(device)
        if index < 5:
            model(images)
            continue
        t0 = time.perf_counter()
        model(images)
        latencies.append((time.perf_counter() - t0) * 1000 / images.size(0))

latencies.sort()
median_latency_ms_per_image = latencies[len(latencies) // 2]

checkpoint = RESULTS / "baseline_cnn.pt"
torch.save(model.state_dict(), checkpoint)
size_bytes = checkpoint.stat().st_size

row = {
    "model": "OversizedCNN",
    "test_accuracy": test_accuracy,
    "parameters": parameter_count,
    "checkpoint_size_bytes": size_bytes,
    "training_seconds": training_seconds,
    "median_cpu_latency_ms_per_image": median_latency_ms_per_image
}
with (RESULTS / "baseline_metrics.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    writer.writeheader()
    writer.writerow(row)

print("\n=== BASELINE RESULTS ===")
print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Parameters: {parameter_count:,}")
print(f"Saved checkpoint: {size_bytes / 1024:.1f} KiB")
print(f"Training time: {training_seconds:.1f} s")
print(f"Median CPU latency: {median_latency_ms_per_image:.4f} ms/image")
print(f"Results: {RESULTS / 'baseline_metrics.csv'}")
