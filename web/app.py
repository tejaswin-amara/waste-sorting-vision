"""WasteSort web app on ONNX Runtime: upload a photo, get litter boxes and bins."""
import io
import os
import threading
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

RELEASE = "https://github.com/tejaswin-amara/waste-sorting-vision/releases/download/weights-v1/"
WEIGHTS = Path(os.environ.get("WEIGHTS_DIR", "/tmp/weights"))
NAMES = ["plastic", "paper", "cardboard", "metal", "glass", "organic", "hazardous", "general"]
BINS = ["Recyclable"] * 5 + ["Organic", "Hazardous", "General"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE, CUT, MAX_BYTES = 1088, 0.35, 4 * 1024 * 1024
app = FastAPI(title="WasteSort")
lock = threading.Lock()


@lru_cache(maxsize=2)
def session(name):
    path = WEIGHTS / name
    if not path.exists():
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(RELEASE + name, part)
        part.replace(path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def tensor(image):
    x = (np.asarray(image, np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)


def keep_indices(boxes, scores, iou=0.4, inside=0.8):
    order = np.argsort(-scores)[:1000]
    b = boxes[order]
    area = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(1).clip(1)
    shared = np.clip(np.minimum(b[:, None, 2:], b[None, :, 2:])
                     - np.maximum(b[:, None, :2], b[None, :, :2]), 0, None).prod(2)
    overlap = shared / (area[:, None] + area[None, :] - shared)
    unique = []
    for i in range(len(b)):
        if all(overlap[i, j] <= iou for j in unique):
            unique.append(i)
    big, small = area[:, None], area[None, :]
    holds = (shared / small > inside) & (small > 0.15 * big) & (small < big)
    group = holds[:, unique].sum(1) >= 2
    nested = shared / np.minimum(big, small) > inside
    kept = []
    for i in unique:
        if not group[i] and not nested[i, kept].any():
            kept.append(i)
    return order[kept]


def detect(image):
    scale = min(SIZE / max(image.size), 800 / min(image.size))
    w, h = (max(1, round(v * scale)) for v in image.size)
    canvas = np.zeros((1, 3, SIZE, SIZE), np.float32)
    canvas[0, :, :h, :w] = tensor(image.resize((w, h), Image.Resampling.BILINEAR))
    boxes, scores = session("detector_v3.onnx").run(None, {"image": canvas})
    use = scores >= CUT
    boxes, scores = boxes[use].clip(0, [w, h, w, h]) / scale, scores[use]
    big = (boxes[:, 2:] - boxes[:, :2]).min(1) >= 16 if len(boxes) else scores > 0
    boxes, scores = boxes[big], scores[big]
    return boxes[keep_indices(boxes, scores)].tolist() if len(boxes) else []


def crop_tensor(image, box):
    x1, y1, x2, y2 = box
    dx, dy = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    crop = image.crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                       min(image.width, int(x2 + dx)), min(image.height, int(y2 + dy))))
    return tensor(crop.resize((224, 224), Image.Resampling.BILINEAR))


def analyse(image):
    boxes = detect(image)
    if not boxes:
        return []
    crops = np.stack([crop_tensor(image, b) for b in boxes])
    logits = session("classifier.onnx").run(None, {"image": crops})[0]
    exp = np.exp(logits - logits.max(1, keepdims=True))
    items = []
    for box, row in zip(boxes, exp / exp.sum(1, keepdims=True)):
        i, prob = int(row.argmax()), float(row.max())
        bin_name = "General" if NAMES[i] != "hazardous" and prob < 0.5 else BINS[i]
        items.append({"box": [round(v) for v in box], "name": NAMES[i],
                      "prob": round(prob, 2), "bin": bin_name})
    return items


def infer(data):
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as raw:
            if raw.width * raw.height > 16_000_000:
                raise HTTPException(413, "image has too many pixels")
            image = ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(415, "not a readable image") from None
    try:
        with lock:
            return analyse(image)
    except Exception as error:
        print("inference failed:", repr(error))
        raise HTTPException(503, "model unavailable, try again",
                            headers={"Retry-After": "10"}) from None


@app.post("/predict")
async def predict(request: Request):
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file too large")
    return {"items": await run_in_threadpool(infer, bytes(data))}


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
