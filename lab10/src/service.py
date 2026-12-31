import hashlib
import json
import time
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "lab08/results/baseline_cnn.onnx"
LOG = ROOT / "logs/requests.jsonl"

LOCK = threading.Lock()

MEAN = 0.2860
STD = 0.3530
MIN_VALUE = -MEAN / STD
MAX_VALUE = (1-MEAN) / STD

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover",
    "Dress", "Coat", "Sandal", "Shirt",
    "Sneaker", "Bag", "Ankle boot"
]

class ImageInput(BaseModel):
    image: list[list[float]]

def normalize_pixels(image):
    x = np.asarray(image, dtype=np.float32)

    if x.shape != (28,28):
        raise ValueError("Expected a 28x28 image.")

    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 255:
        raise ValueError("Raw pixels must be between 0 and 255.")

    return (x/255.0-MEAN)/STD

def prepare_image(image):
    x = np.asarray(image,dtype=np.float32)

    if x.shape != (28,28):
        raise ValueError("Expected a 28x28 grayscale image.")

    if not np.isfinite(x).all():
        raise ValueError("Image contains non-finite values.")

    if x.min() < MIN_VALUE-1e-5 or x.max() > MAX_VALUE+1e-5:
        raise ValueError("Image must contain normalized pixel values.")

    return x.reshape(1,1,28,28)

@asynccontextmanager
async def lifespan(app):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    app.state.session = ort.InferenceSession(
        str(MODEL),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    LOG.parent.mkdir(parents=True,exist_ok=True)

    print("ONNX model loaded successfully.")
    yield

app = FastAPI(
    title="Fashion-MNIST Prediction API",
    version="1.0",
    lifespan=lifespan
)

@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(
        status_code=400,
        content={"detail":"Invalid image input. Expected a 28x28 numeric array."}
    )

@app.middleware("http")
async def request_logging(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "path": request.url.path,
        "status": response.status_code,
        "input_hash": getattr(request.state,"input_hash",None),
        "prediction": getattr(request.state,"prediction",None),
        "confidence": getattr(request.state,"confidence",None),
        "input_mean": getattr(request.state,"input_mean",None),
        "latency_ms": (time.perf_counter()-start)*1000
    }

    with LOCK:
        with LOG.open("a",encoding="utf-8") as f:
            f.write(json.dumps(record)+"\n")

    return response

@app.get("/health")
def health():
    return {"status":"healthy","model":"ONNX CNN"}

@app.post("/predict")
def predict(payload: ImageInput, request: Request):
    try:
        x = prepare_image(payload.image)
    except ValueError as exc:
        raise HTTPException(status_code=400,detail=str(exc))

    session = request.app.state.session
    name = session.get_inputs()[0].name

    logits = session.run(None,{name:x})[0][0]
    probabilities = np.exp(logits-logits.max())
    probabilities /= probabilities.sum()

    prediction = int(probabilities.argmax())
    confidence = float(probabilities[prediction])

    request.state.input_hash = hashlib.sha256(x.tobytes()).hexdigest()
    request.state.prediction = prediction
    request.state.confidence = confidence
    request.state.input_mean = float(x.mean())

    return {
        "prediction": prediction,
        "class_name": CLASSES[prediction],
        "confidence": confidence,
        "probabilities": probabilities.tolist()
    }
