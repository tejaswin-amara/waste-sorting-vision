"""Upload an image, get litter boxes and bins back. Nothing is stored."""
import io
import json
import threading
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

MAX_BYTES, MAX_PIXELS = 10 * 1024 * 1024, 40_000_000
RETRY = {"Retry-After": "5"}
app = FastAPI(title="WasteSort")
busy = threading.Lock()
counts = {"ok": 0, "rejected": 0, "unavailable": 0}
PAGE = """<h1>WasteSort</h1><p>Research demo, not safety advice.</p>
<input type=file id=f accept="image/jpeg,image/png,image/webp"><pre id=o></pre>
<script>f.onchange=async()=>{o.textContent="working...";
const r=await fetch("predict",{method:"POST",body:f.files[0]});
o.textContent=JSON.stringify(await r.json(),null,2)}</script>"""


@lru_cache(maxsize=1)
def get_predictor():
    from wastesort.pipeline import THRESHOLDS, Pipeline
    pipe = Pipeline()
    cut = json.loads(THRESHOLDS.read_text())["det_score"] if THRESHOLDS.exists() else 0.4

    def predict(image):
        boxes, _ = pipe.select(*pipe.detect(image), cut)
        return pipe.classify(image, boxes)

    return predict


def reject(code, reason):
    counts["rejected"] += 1
    raise HTTPException(code, reason)


def decode(data):
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height <= MAX_PIXELS:
                return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        reject(415, "not a readable JPEG, PNG or WebP")
    reject(413, "image has too many pixels")


def infer(image):
    if not busy.acquire(blocking=False):
        counts["unavailable"] += 1
        raise HTTPException(503, "busy, retry shortly", headers=RETRY)
    try:
        return get_predictor()(image)
    except Exception:
        counts["unavailable"] += 1
        raise HTTPException(503, "model unavailable", headers=RETRY) from None
    finally:
        busy.release()


@app.post("/predict")
async def predict(request: Request):
    data = bytearray()
    async for chunk in request.stream():  # read in memory, never spooled to disk
        data += chunk
        if len(data) > MAX_BYTES:
            reject(413, "file is larger than 10 MB")
    image = await run_in_threadpool(decode, bytes(data))
    items = await run_in_threadpool(infer, image)
    counts["ok"] += 1
    return {"items": items, "count": len(items)}


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return "".join(f'wastesort_requests_total{{result="{k}"}} {v}\n' for k, v in counts.items())
