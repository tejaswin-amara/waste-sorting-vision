"""WasteSort web app: explains the pipeline and runs it on an uploaded photo."""
import io
import os
import threading
import urllib.request
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool
from torchvision import models
from torchvision.models.detection import FCOS
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.ops import nms
from torchvision.ops.feature_pyramid_network import LastLevelP6P7
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms.functional import normalize, pil_to_tensor, resize

RELEASE = "https://github.com/tejaswin-amara/waste-sorting-vision/releases/download/weights-v1/"
WEIGHTS = Path(os.environ.get("WEIGHTS_DIR", "/tmp/weights"))
NAMES = ["plastic", "paper", "cardboard", "metal", "glass", "organic", "hazardous", "general"]
BINS = ["Recyclable"] * 5 + ["Organic", "Hazardous", "General"]
MAX_BYTES, CUT = 4 * 1024 * 1024, 0.4
app = FastAPI(title="WasteSort")
lock = threading.Lock()


def state(name):
    path = WEIGHTS / name
    if not path.exists():
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(RELEASE + name, part)
        part.replace(path)
    return torch.load(path, map_location="cpu", weights_only=True)


@lru_cache(maxsize=1)
def load_models():
    body = models.resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
    backbone = _resnet_fpn_extractor(body, 3, returned_layers=[2, 3, 4],
                                     extra_blocks=LastLevelP6P7(256, 256))
    det = FCOS(backbone, num_classes=2, min_size=800, max_size=1333, score_thresh=0.05)
    det.load_state_dict(state("detector.pt"))
    cls = models.convnext_tiny(num_classes=len(NAMES))
    cls.load_state_dict(state("classifier.pt"))
    return det.eval(), cls.eval()


def keep_indices(boxes, scores, iou=0.4, inside=0.8):
    index = nms(boxes, scores, iou)
    b = boxes[index]
    area = (b[:, 2:] - b[:, :2]).prod(1).clamp(min=1)
    shared = (torch.minimum(b[:, None, 2:], b[None, :, 2:])
              - torch.maximum(b[:, None, :2], b[None, :, :2])).clamp(min=0).prod(2)
    big, small = area[:, None], area[None, :]
    group = (((shared / small > inside) & (small > 0.15 * big) & (small < big)).sum(1) >= 2).tolist()
    nested = (shared / torch.minimum(big, small) > inside).tolist()
    kept = []
    for i in range(len(b)):
        if not group[i] and not any(nested[i][j] for j in kept):
            kept.append(i)
    return [int(index[i]) for i in kept]


def crop_tensor(image, box):
    x1, y1, x2, y2 = box
    dx, dy = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    crop = image.crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                       min(image.width, int(x2 + dx)), min(image.height, int(y2 + dy))))
    x = pil_to_tensor(resize(crop, [224, 224])).float() / 255
    return normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


@torch.inference_mode()
def analyse(image):
    det, cls = load_models()
    out = det([pil_to_tensor(image).float() / 255])[0]
    boxes, scores = out["boxes"], out["scores"]
    use = (out["labels"] == 1) & (scores >= CUT) & ((boxes[:, 2:] - boxes[:, :2]).amin(1) >= 16)
    boxes, scores = boxes[use], scores[use]
    boxes = boxes[keep_indices(boxes, scores)].tolist()
    if not boxes:
        return []
    probs = cls(torch.stack([crop_tensor(image, b) for b in boxes])).softmax(1)
    items = []
    for box, row in zip(boxes, probs):
        prob, i = (v.item() for v in row.max(0))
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
    except Exception:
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
