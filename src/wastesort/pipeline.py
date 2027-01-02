# DRAFT — UNTESTED
"""Detect litter, classify each crop, route it to a bin and draw it with OpenCV."""
import argparse
import json
from pathlib import Path

import cv2
import torch
import torchvision
import yaml
from PIL import Image
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor

from wastesort.train_cls import EVAL_TF, padded
from wastesort.train_det import SIDE, build_model

DRIVE = Path("/content/drive/MyDrive/wastesort")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLDS = Path("configs/thresholds.json")


def keep_indices(boxes, scores, iou=0.4, inside=0.8):
    """Remove duplicates, nested parts and boxes that wrap several items."""
    index = nms(boxes, scores, iou)
    b = boxes[index]
    area = (b[:, 2:] - b[:, :2]).prod(1).clamp(min=1)
    shared = (torch.minimum(b[:, None, 2:], b[None, :, 2:])
              - torch.maximum(b[:, None, :2], b[None, :, :2])).clamp(min=0).prod(2)
    big, small = area[:, None], area[None, :]
    holds = (shared / small > inside) & (small > 0.15 * big) & (small < big)
    group = (holds.sum(1) >= 2).tolist()
    nested = (shared / torch.minimum(big, small) > inside).tolist()
    kept = []
    for i in range(len(b)):
        # ponytail: box rules cannot separate piles, upgrade to instance masks
        if not group[i] and not any(nested[i][j] for j in kept):
            kept.append(i)
    return [int(index[i]) for i in kept]


def route(item, prob):
    if item["name"] != "hazardous" and prob < 0.5:
        return "BIN_GENERAL"
    return item["bin"]


class Pipeline:
    def __init__(self, det="runs_det_more/fcos_v2", cls="runs_v2/convnext_tiny_adamw"):
        config = yaml.safe_load(Path("configs/taxonomy.yaml").read_text())
        self.classes = sorted(config["classes"], key=lambda c: c["id"])
        self.det = self._load(build_model(), det)
        self.cls = self._load(torchvision.models.get_model(
            "convnext_tiny", num_classes=len(self.classes)), cls)

    @staticmethod
    def _load(model, folder):
        weights = torch.load(DRIVE / folder / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        return model.to(DEVICE).eval()

    @torch.inference_mode()
    def detect(self, image):
        scale = min(1.0, SIDE / max(image.size))
        small = image.resize((round(image.width * scale), round(image.height * scale)))
        out = self.det([to_tensor(small).to(DEVICE)])[0]
        litter = out["labels"] == 1
        return out["boxes"][litter].float().cpu() / scale, out["scores"][litter].float().cpu()

    def detect_tiled(self, image, tiles):
        """Whole frame plus overlapping zoomed tiles, to find smaller litter."""
        parts = [self.detect(image)]
        width, height = image.size
        tw, th = int(width / tiles * 1.2), int(height / tiles * 1.2)
        for n in range(tiles * tiles if tiles > 1 else 0):
            left = min(n % tiles * width // tiles, width - tw)
            top = min(n // tiles * height // tiles, height - th)
            boxes, scores = self.detect(image.crop((left, top, left + tw, top + th)))
            # Drop items cut by a tile edge, unless it is also the frame edge
            whole = (((boxes[:, 0] > 4) | (left == 0)) & ((boxes[:, 1] > 4) | (top == 0))
                     & ((boxes[:, 2] < tw - 4) | (left + tw >= width))
                     & ((boxes[:, 3] < th - 4) | (top + th >= height)))
            parts.append((boxes[whole] + torch.tensor([left, top, left, top]), scores[whole]))
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    @staticmethod
    def select(boxes, scores, min_score):
        size = (boxes[:, 2:] - boxes[:, :2]).amin(1) if len(boxes) else scores
        usable = (scores >= min_score) & (size >= 16)
        boxes, scores = boxes[usable], scores[usable]
        index = keep_indices(boxes, scores)
        return boxes[index], scores[index]

    @torch.inference_mode()
    def classify(self, image, boxes):
        if not len(boxes):
            return []
        crops = [EVAL_TF(image.crop(padded(b, *image.size))) for b in boxes.tolist()]
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            logits = self.cls(torch.stack(crops).to(DEVICE))
        probs = logits.float().softmax(1).cpu()
        results = []
        for box, row in zip(boxes.tolist(), probs):
            prob, index = row.max(0)
            item = self.classes[index.item()]
            results.append({"box": [int(v) for v in box], "name": item["name"],
                            "prob": prob.item(), "bin": route(item, prob.item())})
        return results


def draw(frame, results):
    thick = max(2, frame.shape[1] // 500)
    for number, item in enumerate(results, 1):
        x1, y1, x2, y2 = item["box"]
        color = (0, 0, 255) if item["bin"] == "BIN_HAZARDOUS" else (0, 160, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        cv2.putText(frame, str(number), (x1 + 4, y1 + 12 * thick),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thick, color, thick)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit("could not read the image; use a JPG or PNG")
    tuned = THRESHOLDS.exists()
    min_score = json.loads(THRESHOLDS.read_text())["det_score"] if tuned else 0.4
    print("detection cut-off", min_score, "(tuned on val)" if tuned else "(untuned)")
    pipeline = Pipeline()
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    boxes, _ = pipeline.select(*pipeline.detect(image), min_score)
    results = pipeline.classify(image, boxes)
    for number, item in enumerate(results, 1):
        print(f"#{number}: {item['name']} {item['prob']:.2f} -> {item['bin']}")
    cv2.imwrite("/content/demo_out.jpg", draw(frame, results))


if __name__ == "__main__":
    main()
