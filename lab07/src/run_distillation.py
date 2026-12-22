import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)

class TeacherCNN(nn.Module):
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
train_data = datasets.FashionMNIST(ROOT / "data", train=True, download=False, transform=transform)
test_data = datasets.FashionMNIST(ROOT / "data", train=False, download=False, transform=transform)
train_loader = DataLoader(train_data, batch_size=256, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

teacher_path = RESULTS / "baseline_cnn.pt"
teacher = TeacherCNN()
teacher.load_state_dict(torch.load(teacher_path, map_location="cpu", weights_only=True))
teacher.eval()
for parameter in teacher.parameters():
    parameter.requires_grad_(False)

def evaluate(model):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in test_loader:
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total

def latency_ms_per_image(model):
    values = []
    model.eval()
    with torch.inference_mode():
        for index, (images, _) in enumerate(test_loader):
            if index >= 30:
                break
            if index < 5:
                model(images)
                continue
            start = time.perf_counter()
            model(images)
            values.append((time.perf_counter() - start) * 1000 / images.size(0))
    values.sort()
    return values[len(values) // 2]

def train_student(use_distillation):
    torch.manual_seed(2027)
    model = StudentCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    ce = nn.CrossEntropyLoss()
    kl = nn.KLDivLoss(reduction="batchmean")
    temperature = 4.0
    alpha = 0.5

    name = "Distilled student" if use_distillation else "Student CE only"
    print(f"\n=== Training {name} for 5 epochs ===", flush=True)

    for epoch in range(5):
        model.train()
        total_loss = seen = 0

        for images, labels in train_loader:
            optimizer.zero_grad()
            student_logits = model(images)
            label_loss = ce(student_logits, labels)

            if use_distillation:
                with torch.no_grad():
                    teacher_logits = teacher(images)
                distill_loss = kl(
                    F.log_softmax(student_logits / temperature, dim=1),
                    F.softmax(teacher_logits / temperature, dim=1)
                ) * (temperature ** 2)
                loss = alpha * label_loss + (1 - alpha) * distill_loss
            else:
                loss = label_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        print(f"Epoch {epoch + 1}/5 | loss={total_loss / seen:.4f}", flush=True)

    accuracy = evaluate(model)
    latency = latency_ms_per_image(model)
    parameters = sum(p.numel() for p in model.parameters())
    filename = "student_distilled.pt" if use_distillation else "student_ce_only.pt"
    checkpoint = RESULTS / filename
    torch.save(model.state_dict(), checkpoint)

    return {
        "model": name,
        "test_accuracy": accuracy,
        "parameters": parameters,
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "median_cpu_latency_ms_per_image": latency
    }

rows = [{
    "model": "Teacher baseline",
    "test_accuracy": evaluate(teacher),
    "parameters": sum(p.numel() for p in teacher.parameters()),
    "checkpoint_size_bytes": teacher_path.stat().st_size,
    "median_cpu_latency_ms_per_image": latency_ms_per_image(teacher)
}]
rows.append(train_student(False))
rows.append(train_student(True))

out = RESULTS / "distillation_comparison.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n=== DISTILLATION COMPARISON ===")
for row in rows:
    print(
        f"{row['model']}: accuracy={row['test_accuracy']:.4f}, "
        f"parameters={row['parameters']:,}, "
        f"size={row['checkpoint_size_bytes'] / 1024:.1f} KiB, "
        f"latency={row['median_cpu_latency_ms_per_image']:.4f} ms/image"
    )
print(f"Saved: {out}")
