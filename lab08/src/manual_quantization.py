import csv
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

checkpoint = ROOT.parent / "lab07" / "results" / "baseline_cnn.pt"
if not checkpoint.exists():
    raise FileNotFoundError(f"Missing Lab 07 baseline checkpoint: {checkpoint}")

state = torch.load(checkpoint, map_location="cpu", weights_only=True)
weight = state["classifier.1.weight"].to(torch.float32)

def quantize_reconstruct(tensor, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1

    if per_channel:
        # One symmetric scale for each output channel (row).
        scale = tensor.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    else:
        scale = tensor.abs().amax().clamp_min(1e-12) / qmax

    quantized = torch.round(tensor / scale).clamp(-qmax, qmax)
    reconstructed = quantized * scale
    mse = torch.mean((tensor - reconstructed) ** 2).item()
    max_error = torch.max(torch.abs(tensor - reconstructed)).item()
    return mse, max_error

rows = []
for bits in (8, 4, 2):
    for per_channel in (False, True):
        mse, max_error = quantize_reconstruct(weight, bits, per_channel)
        row = {
            "tensor": "classifier.1.weight",
            "shape": str(tuple(weight.shape)),
            "bits": bits,
            "scaling": "per-channel" if per_channel else "per-tensor",
            "mse": mse,
            "maximum_absolute_error": max_error
        }
        rows.append(row)
        print(
            f"{bits}-bit | {row['scaling']:<11} | "
            f"MSE={mse:.8e} | max error={max_error:.6f}"
        )

out = RESULTS / "manual_quantization.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nTensor: classifier.1.weight, shape={tuple(weight.shape)}")
print(f"Saved: {out}")
