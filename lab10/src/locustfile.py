from pathlib import Path
import random

import numpy as np
from locust import HttpUser, task, constant
from torchvision.datasets import FashionMNIST

ROOT = Path(__file__).resolve().parents[1]

data = FashionMNIST(
    ROOT.parent / "lab07/data",
    train=False,
    download=False
)

indices = np.random.default_rng(42).choice(
    len(data),128,replace=False
)

payloads = [
    {
        "image": (
            (data.data[int(i)].numpy().astype(np.float32)/255
             -0.2860)/0.3530
        ).tolist()
    }
    for i in indices
]

class PredictionUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        with self.client.post(
            "/predict",
            json=random.choice(payloads),
            catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure("Prediction request failed")
            elif len(response.json().get("probabilities",[])) != 10:
                response.failure("Invalid prediction")
