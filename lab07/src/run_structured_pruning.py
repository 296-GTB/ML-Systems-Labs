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
DEVICE = torch.device("cpu")
RATES = [0.10, 0.25, 0.50]

torch.manual_seed(42)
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

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])
train_data = datasets.FashionMNIST(ROOT / "data", train=True, download=False, transform=transform)
test_data = datasets.FashionMNIST(ROOT / "data", train=False, download=False, transform=transform)
train_loader = DataLoader(train_data, batch_size=256, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

baseline_path = RESULTS / "baseline_cnn.pt"
if not baseline_path.exists():
    raise FileNotFoundError(f"Run Task 1 first; missing {baseline_path}")

def keep_filter_indices(conv, remove_rate):
    norms = conv.weight.detach().pow(2).sum(dim=(1, 2, 3)).sqrt()
    keep_count = max(1, round(conv.out_channels * (1 - remove_rate)))
    return torch.argsort(norms, descending=True)[:keep_count].sort().values

def make_compact_model(rate, baseline):
    old_convs = [baseline.features[i] for i in (0, 3, 6)]
    keep = [keep_filter_indices(conv, rate) for conv in old_convs]
    channels = tuple(len(indices) for indices in keep)
    compact = CNN(channels)

    with torch.no_grad():
        new_convs = [compact.features[i] for i in (0, 3, 6)]
        for new_conv, old_conv, out_idx in zip(new_convs, old_convs, keep):
            in_idx = None
            if old_conv.in_channels != 1:
                previous = keep[old_convs.index(old_conv) - 1]
                in_idx = previous

            weights = old_conv.weight.index_select(0, out_idx)
            if in_idx is not None:
                weights = weights.index_select(1, in_idx)
            new_conv.weight.copy_(weights)
            new_conv.bias.copy_(old_conv.bias.index_select(0, out_idx))

        # The third convolution's output is flattened as channel × 3 × 3.
        spatial = torch.arange(9)
        fc_columns = (keep[2][:, None] * 9 + spatial[None, :]).reshape(-1)
        compact.classifier[1].weight.copy_(
            baseline.classifier[1].weight.index_select(1, fc_columns)
        )
        compact.classifier[1].bias.copy_(baseline.classifier[1].bias)
        compact.classifier[3].weight.copy_(baseline.classifier[3].weight)
        compact.classifier[3].bias.copy_(baseline.classifier[3].bias)

    return compact.to(DEVICE), channels

def evaluate(model):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in test_loader:
            logits = model(images.to(DEVICE))
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total

def latency_ms_per_image(model):
    samples = []
    model.eval()
    with torch.inference_mode():
        for index, (images, _) in enumerate(test_loader):
            if index >= 25:
                break
            if index < 5:
                model(images)
                continue
            start = time.perf_counter()
            model(images)
            samples.append((time.perf_counter() - start) * 1000 / images.size(0))
    samples.sort()
    return samples[len(samples) // 2]

baseline = CNN().to(DEVICE)
baseline.load_state_dict(torch.load(baseline_path, map_location=DEVICE, weights_only=True))
rows = []

for rate in RATES:
    print(f"\n=== Structured filter pruning: remove {rate:.0%} per convolution ===", flush=True)
    model, channels = make_compact_model(rate, baseline)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(3):
        model.train()
        total_loss = seen = 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
        print(f"Fine-tune epoch {epoch + 1}/3 | loss={total_loss / seen:.4f}", flush=True)

    accuracy = evaluate(model)
    latency = latency_ms_per_image(model)
    parameter_count = sum(p.numel() for p in model.parameters())
    checkpoint = RESULTS / f"structured_filters_{int(rate * 100)}pct.pt"
    torch.save(model.state_dict(), checkpoint)

    row = {
        "filter_removal_rate": rate,
        "conv_channels": str(channels),
        "test_accuracy": accuracy,
        "parameters": parameter_count,
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "median_cpu_latency_ms_per_image": latency
    }
    rows.append(row)
    print(
        f"Channels={channels} | accuracy={accuracy:.4f} | "
        f"parameters={parameter_count:,} | latency={latency:.4f} ms/image",
        flush=True
    )

out = RESULTS / "structured_pruning.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved structured pruning comparison: {out}")
