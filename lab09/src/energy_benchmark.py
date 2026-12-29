import time
import csv

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from codecarbon import OfflineEmissionsTracker

from benchmark_cpu import (
    ROOT, RESULTS, OversizedCNN,
    load_model, load_inputs
)

torch.manual_seed(42)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_data = datasets.FashionMNIST(
    ROOT.parent / "lab07/data",
    train=True,
    download=False,
    transform=transform
)

loader = DataLoader(
    train_data,
    batch_size=256,
    shuffle=True,
    num_workers=0
)

model = OversizedCNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

def tracker(name):
    return OfflineEmissionsTracker(
        country_iso_code="POL",
        project_name=name,
        measure_power_secs=1,
        output_dir=str(RESULTS),
        output_file=f"{name}_emissions.csv",
        log_level="error"
    )

print("=== TRAINING ENERGY ===", flush=True)

training_tracker = tracker("training")

training_tracker.start()
start = time.perf_counter()

try:
    model.train()

    for images, labels in loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

finally:
    training_time = time.perf_counter() - start
    training_co2 = training_tracker.stop()

print(f"Training duration: {training_time:.2f} seconds")
print(f"Estimated CO2: {training_co2:.8f} kg")

print("\n=== INFERENCE ENERGY ===", flush=True)

model = load_model()
inputs = load_inputs()

with torch.inference_mode():
    for _ in range(10):
        model(inputs[:1])

inference_tracker = tracker("inference")
inference_tracker.start()

start = time.perf_counter()

try:
    with torch.inference_mode():
        for i in range(30000):
            index = i % len(inputs)
            model(inputs[index:index+1])

finally:
    inference_time = time.perf_counter() - start
    inference_co2 = inference_tracker.stop()

print(f"Inference duration: {inference_time:.2f} seconds")
print(f"Estimated CO2: {inference_co2:.8f} kg")

with (RESULTS / "energy_workloads.csv").open("w",newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "workload","images","duration_seconds",
        "estimated_co2_kg"
    ])

    writer.writerow([
        "Training (1 epoch)",len(train_data),
        training_time,training_co2
    ])

    writer.writerow([
        "Single-image inference",30000,
        inference_time,inference_co2
    ])

print("\nSUCCESS: Energy benchmarking completed.")
