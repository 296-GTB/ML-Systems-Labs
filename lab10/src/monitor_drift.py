import json
import argparse
from datetime import datetime, timezone
from collections import deque

import numpy as np
import requests
from scipy.stats import ks_2samp
from torchvision.datasets import FashionMNIST

from service import ROOT, LOG, normalize_pixels, MIN_VALUE, MAX_VALUE

parser = argparse.ArgumentParser()
parser.add_argument("--simulate",action="store_true")
args = parser.parse_args()

data_dir = ROOT.parent / "lab07/data"

train = FashionMNIST(data_dir,train=True,download=False)
test = FashionMNIST(data_dir,train=False,download=False)

rng = np.random.default_rng(42)

reference = [
    float(normalize_pixels(train.data[int(i)].numpy()).mean())
    for i in rng.choice(len(train),1000,replace=False)
]

def recent_inputs():
    values = deque(maxlen=200)

    with LOG.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (
                row.get("path") == "/predict"
                and row.get("status") == 200
                and row.get("input_mean") is not None
            ):
                values.append(row["input_mean"])

    return list(values)

def check_drift(label):
    recent = recent_inputs()

    if len(recent) < 200:
        raise RuntimeError("Not enough prediction requests.")

    statistic,p = ks_2samp(reference,recent)
    alert = bool(p < 0.01)

    result = {
        "timestamp":datetime.now(timezone.utc).isoformat(),
        "scenario":label,
        "reference_samples":len(reference),
        "recent_samples":len(recent),
        "ks_statistic":float(statistic),
        "p_value":float(p),
        "alert":alert
    }

    print(json.dumps(result,indent=2))
    print("DRIFT ALERT" if alert else "NO DRIFT ALERT")

    with (ROOT / "logs/drift_alerts.jsonl").open(
        "a",encoding="utf-8"
    ) as f:
        f.write(json.dumps(result)+"\n")

    return result

results = [check_drift("Before simulated shift")]

if args.simulate:
    print("\nSending 200 shifted images...")

    with requests.Session() as session:
        for i in rng.choice(len(test),200,replace=False):
            image = normalize_pixels(test.data[int(i)].numpy())
            shifted = np.clip(image+0.8,MIN_VALUE,MAX_VALUE)

            response = session.post(
                "http://127.0.0.1:8000/predict",
                json={"image":shifted.tolist()},
                timeout=15
            )
            response.raise_for_status()

    results.append(check_drift("After simulated shift"))

(ROOT / "results/drift_metrics.json").write_text(
    json.dumps(results,indent=2),
    encoding="utf-8"
)

print("\nSUCCESS: Drift monitoring completed.")
