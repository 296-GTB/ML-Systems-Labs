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
SPARSITIES = [0.25, 0.50, 0.75, 0.90, 0.95]

torch.manual_seed(42)
torch.set_num_threads(6)

class OversizedCNN(nn.Module):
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
train_data = datasets.FashionMNIST(ROOT / "data", train=True, download=False, transform=transform)
test_data = datasets.FashionMNIST(ROOT / "data", train=False, download=False, transform=transform)
train_loader = DataLoader(train_data, batch_size=256, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

baseline_path = RESULTS / "baseline_cnn.pt"
if not baseline_path.exists():
    raise FileNotFoundError(f"Run Task 1 first; missing {baseline_path}")

def weight_parameters(model):
    return [(name, parameter) for name, parameter in model.named_parameters()
            if name.endswith("weight") and parameter.ndim >= 2]

def make_masks(model, sparsity, method):
    pairs = weight_parameters(model)
    masks = {}

    if method == "global":
        flat = torch.cat([p.detach().abs().flatten() for _, p in pairs])
        prune_count = int(round(flat.numel() * sparsity))
        order = torch.argsort(flat)
        flat_mask = torch.ones(flat.numel(), dtype=torch.bool)
        flat_mask[order[:prune_count]] = False

        offset = 0
        for name, parameter in pairs:
            count = parameter.numel()
            masks[name] = flat_mask[offset:offset + count].view_as(parameter)
            offset += count

    elif method == "layerwise":
        for name, parameter in pairs:
            flat = parameter.detach().abs().flatten()
            prune_count = int(round(flat.numel() * sparsity))
            order = torch.argsort(flat)
            mask = torch.ones(flat.numel(), dtype=torch.bool)
            mask[order[:prune_count]] = False
            masks[name] = mask.view_as(parameter)
    else:
        raise ValueError(method)

    return masks

def apply_masks(model, masks):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in masks:
                parameter.mul_(masks[name])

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
    values = []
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
            values.append((time.perf_counter() - start) * 1000 / images.size(0))
    values.sort()
    return values[len(values) // 2]

rows = []
for method in ("global", "layerwise"):
    for sparsity in SPARSITIES:
        print(f"\n=== {method} pruning: {sparsity:.0%} sparsity ===", flush=True)
        model = OversizedCNN().to(DEVICE)
        model.load_state_dict(torch.load(baseline_path, map_location=DEVICE, weights_only=True))
        masks = make_masks(model, sparsity, method)
        apply_masks(model, masks)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(3):
            model.train()
            running_loss = 0.0
            seen = 0
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                apply_masks(model, masks)
                running_loss += loss.item() * labels.size(0)
                seen += labels.size(0)
            print(f"Fine-tune epoch {epoch + 1}/3 | loss={running_loss / seen:.4f}", flush=True)

        accuracy = evaluate(model)
        latency = latency_ms_per_image(model)
        actual_zeros = sum(
            int((parameter == 0).sum().item())
            for _, parameter in weight_parameters(model)
        )
        total_weights = sum(parameter.numel() for _, parameter in weight_parameters(model))
        checkpoint = RESULTS / f"{method}_{int(sparsity * 100)}pct.pt"
        torch.save(model.state_dict(), checkpoint)

        row = {
            "method": method,
            "target_sparsity": sparsity,
            "actual_weight_sparsity": actual_zeros / total_weights,
            "test_accuracy": accuracy,
            "parameters": sum(p.numel() for p in model.parameters()),
            "zero_weights": actual_zeros,
            "total_prunable_weights": total_weights,
            "checkpoint_size_bytes": checkpoint.stat().st_size,
            "median_cpu_latency_ms_per_image": latency
        }
        rows.append(row)
        print(f"Accuracy={accuracy:.4f} | actual sparsity={row['actual_weight_sparsity']:.3f} "
              f"| latency={latency:.4f} ms/image", flush=True)

out = RESULTS / "magnitude_pruning.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved pruning comparison: {out}")
