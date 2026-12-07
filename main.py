import io
import time
from collections import defaultdict
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)
model.eval()
preprocess = weights.transforms()
labels = weights.meta["categories"]

app = FastAPI(title="Image Classifier")

# In-memory log of (actual_label, predicted_label) pairs for live evaluation
evaluation_history = []


class FeedbackRequest(BaseModel):
    actual: str
    predicted: str


def compute_metrics():
    total = len(evaluation_history)
    if total == 0:
        return {
            "total_evaluated": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "classes": [],
            "confusion_matrix": [],
        }

    correct = sum(1 for actual, pred in evaluation_history if actual == pred)
    accuracy = round((correct / total) * 100, 2)

    # Collect unique classes involved so far (limit to top 6 recent classes for clean UI table)
    classes = sorted(list({lbl for pair in evaluation_history for lbl in pair}))[-6:]

    # Build confusion matrix: rows = Actual, cols = Predicted
    matrix = []
    for actual_cls in classes:
        row = []
        for pred_cls in classes:
            count = sum(
                1 for a, p in evaluation_history if a == actual_cls and p == pred_cls
            )
            row.append(count)
        matrix.append(row)

    # Macro Precision, Recall, and F1 Score across active classes
    precisions, recalls, f1s = [], [], []
    for cls in classes:
        tp = sum(1 for a, p in evaluation_history if a == cls and p == cls)
        fp = sum(1 for a, p in evaluation_history if a != cls and p == cls)
        fn = sum(1 for a, p in evaluation_history if a == cls and p != cls)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    n = len(classes)
    return {
        "total_evaluated": total,
        "accuracy": accuracy,
        "precision": round((sum(precisions) / n) * 100, 2),
        "recall": round((sum(recalls) / n) * 100, 2),
        "f1_score": round((sum(f1s) / n) * 100, 2),
        "classes": classes,
        "confusion_matrix": matrix,
    }


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics():
    return compute_metrics()


@app.post("/feedback")
def submit_feedback(item: FeedbackRequest):
    evaluation_history.append((item.actual.strip().lower(), item.predicted.strip().lower()))
    return compute_metrics()


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    start_time = time.perf_counter()
    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Sahi image file upload karo")

    width, height = image.size
    batch = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        probs = model(batch).softmax(dim=1)[0]

    # Calculate Shannon entropy as an uncertainty score
    entropy = -torch.sum(probs * torch.log(probs + 1e-9)).item()
    inference_ms = round((time.perf_counter() - start_time) * 1000, 1)

    top = torch.topk(probs, 3)
    return {
        "predictions": [
            {"label": labels[i], "confidence": round(p * 100, 2)}
            for p, i in zip(top.values.tolist(), top.indices.tolist())
        ],
        "telemetry": {
            "inference_time_ms": inference_ms,
            "resolution": f"{width}x{height}",
            "entropy": round(entropy, 3),
        },
    }