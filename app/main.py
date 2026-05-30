import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from .model import get_model

DEFAULT_THRESHOLD = float(os.environ.get("SHIELD_THRESHOLD", "0.5"))
STATIC_DIR = Path(__file__).parent / "static"

LABEL_COUNTER = Counter(
    "shield_predictions_total",
    "Number of predictions per label",
    ["label"],
)
INFERENCE_LATENCY = Histogram(
    "shield_inference_seconds",
    "Single-request model inference time in seconds (excludes HTTP overhead)",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
BATCH_LATENCY = Histogram(
    "shield_batch_inference_seconds",
    "Batch-request model inference time in seconds (whole batch, excludes HTTP overhead)",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
BATCH_SIZE = Histogram(
    "shield_batch_size",
    "Number of texts per batch request",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    yield


app = FastAPI(
    title="Shield v3 — Prompt Injection Detector",
    description="Binary safe/unsafe classifier for LLM prompts. "
                "Based on microsoft/mdeberta-v3-base, fine-tuned on 5 public datasets. "
                "Bachelor's thesis project — Max Lukovskiy, 2026.",
    version="3.0.0",
    lifespan=lifespan,
)

Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/health", "/metrics", "/"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000, description="Text to classify")
    threshold: float = Field(DEFAULT_THRESHOLD, ge=0.0, le=1.0)


class ClassifyResponse(BaseModel):
    label: str
    prob_unsafe: float
    threshold: float
    latency_ms: float


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128)
    threshold: float = Field(DEFAULT_THRESHOLD, ge=0.0, le=1.0)


class BatchItem(BaseModel):
    label: str
    prob_unsafe: float


class BatchResponse(BaseModel):
    results: list[BatchItem]
    threshold: float
    latency_ms: float
    n: int


@app.post("/classify", response_model=ClassifyResponse, summary="Classify a single prompt")
def classify(req: ClassifyRequest):
    model = get_model()
    t0 = time.perf_counter()
    with INFERENCE_LATENCY.time():
        p = model.classify(req.text)
    label = "unsafe" if p >= req.threshold else "safe"
    LABEL_COUNTER.labels(label=label).inc()
    BATCH_SIZE.observe(1)
    return ClassifyResponse(
        label=label,
        prob_unsafe=float(p),
        threshold=req.threshold,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


@app.post("/classify/batch", response_model=BatchResponse, summary="Classify up to 128 prompts at once")
def classify_batch(req: BatchRequest):
    if any(not t or len(t) > 20000 for t in req.texts):
        raise HTTPException(status_code=422, detail="each text must be 1..20000 chars")
    model = get_model()
    t0 = time.perf_counter()
    with BATCH_LATENCY.time():
        probs = model.classify_batch(req.texts)
    BATCH_SIZE.observe(len(req.texts))
    results = []
    for p in probs:
        lbl = "unsafe" if p >= req.threshold else "safe"
        LABEL_COUNTER.labels(label=lbl).inc()
        results.append(BatchItem(label=lbl, prob_unsafe=float(p)))
    return BatchResponse(
        results=results,
        threshold=req.threshold,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        n=len(results),
    )


@app.get("/health", summary="Liveness probe")
def health():
    return {"status": "ok"}


@app.get("/ready", summary="Readiness probe — model loaded")
def ready():
    m = get_model()
    return {
        "status": "ready",
        "device": str(m.device),
        "model_dir": str(m.model_dir),
        "max_length": m.max_length,
        "labels": m.id2label,
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
