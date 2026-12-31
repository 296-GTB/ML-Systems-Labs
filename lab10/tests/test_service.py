import sys
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from torchvision.datasets import FashionMNIST

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))

import service

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original_log = service.LOG
    service.LOG = tmp_path_factory.mktemp("logs") / "requests.jsonl"

    try:
        with TestClient(service.app) as client:
            yield client
    finally:
        service.LOG = original_log

def test_normalization():
    image = service.normalize_pixels(np.zeros((28,28)))
    assert np.allclose(image, service.MIN_VALUE)

    image = service.normalize_pixels(np.full((28,28),255))
    assert np.allclose(image, service.MAX_VALUE)

def test_preparation():
    image = service.prepare_image(np.zeros((28,28)))
    assert image.shape == (1,1,28,28)
    assert image.dtype == np.float32

def test_invalid_preprocessing():
    with pytest.raises(ValueError):
        service.prepare_image(np.zeros((10,10)))

    with pytest.raises(ValueError):
        service.prepare_image(np.full((28,28),100))

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_prediction(client):
    response = client.post(
        "/predict",
        json={"image":np.zeros((28,28)).tolist()}
    )

    assert response.status_code == 200

    result = response.json()
    assert len(result["probabilities"]) == 10
    assert abs(sum(result["probabilities"])-1) < 1e-5
    assert 0 <= result["prediction"] < 10

def test_invalid_shape(client):
    response = client.post(
        "/predict",
        json={"image":[[0,0],[0,0]]}
    )
    assert response.status_code == 400

def test_invalid_range(client):
    response = client.post(
        "/predict",
        json={"image":np.full((28,28),100).tolist()}
    )
    assert response.status_code == 400

def test_missing_image(client):
    response = client.post("/predict",json={})
    assert response.status_code == 400

def test_accuracy_regression(client):
    dataset = FashionMNIST(
        ROOT.parent / "lab07/data",
        train=False,
        download=True
    )

    indices = np.random.default_rng(42).choice(
        len(dataset),1000,replace=False
    )

    correct = 0

    for index in indices:
        image = dataset.data[int(index)].numpy()
        label = int(dataset.targets[int(index)])
        normalized = service.normalize_pixels(image)

        response = client.post(
            "/predict",
            json={"image":normalized.tolist()}
        )

        assert response.status_code == 200
        correct += response.json()["prediction"] == label

    accuracy = correct/1000
    threshold = 0.9067-0.02

    result = {
        "test_images":1000,
        "accuracy":accuracy,
        "threshold":threshold,
        "passed":accuracy >= threshold
    }

    (ROOT / "results/regression_metrics.json").write_text(
        json.dumps(result,indent=2),
        encoding="utf-8"
    )

    print(f"\nRegression accuracy: {accuracy:.4f}")
    print(f"Required threshold: {threshold:.4f}")

    assert accuracy >= threshold
