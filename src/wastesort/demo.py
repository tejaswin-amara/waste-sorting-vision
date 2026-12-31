# DRAFT — UNTESTED
"""Detect litter, classify each crop, route to a bin and draw it with OpenCV."""
import argparse
from pathlib import Path

import cv2
import torch
import torchvision
import yaml
from PIL import Image
from torchvision.transforms.functional import to_tensor

from wastesort.train_cls import EVAL_TF
from wastesort.train_det import build_model

DRIVE = Path("/content/drive/MyDrive/wastesort")


def load_models():
    det = build_model()
    cls = torchvision.models.get_model("convnext_tiny", num_classes=8)
    for model, path in ((det, "runs_det/fcos"), (cls, "runs_b64/convnext_tiny_adamw")):
        state = torch.load(DRIVE / path / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.cuda().eval()
    return det, cls


def route(item, prob):
    # ponytail: fixed cut-off, upgrade to a PR-curve hazard threshold before reporting
    if item["name"] != "hazardous" and prob < 0.5:
        return "BIN_GENERAL"
    return item["bin"]


@torch.inference_mode()
def analyse(frame, det, cls, classes, min_score):
    height, width = frame.shape[:2]
    scale = min(1.0, 1024 / max(height, width))
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out = det([to_tensor(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).cuda()])[0]
    results = []
    for box, score, label in zip(out["boxes"] / scale, out["scores"], out["labels"]):
        x1, y1, x2, y2 = (int(v) for v in box.tolist())
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
        if label != 1 or score < min_score or min(x2 - x1, y2 - y1) < 16:
            continue
        crop = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        probs = cls(EVAL_TF(crop)[None].cuda()).softmax(1)[0]
        prob, index = probs.max(0)
        item = classes[index.item()]
        results.append(((x1, y1, x2, y2), item["name"], prob.item(), route(item, prob.item())))
    return results


def draw(frame, results):
    thick = max(2, frame.shape[1] // 500)
    for (x1, y1, x2, y2), name, prob, bin_name in results:
        color = (0, 0, 255) if bin_name == "BIN_HAZARDOUS" else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        cv2.putText(frame, f"{name} {prob:.2f} {bin_name[4:]}", (x1, max(y1 - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, thick * 0.35, color, thick)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--min-score", type=float, default=0.3)
    args = parser.parse_args()
    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit("could not read the image; use a JPG or PNG")
    config = yaml.safe_load(Path("configs/taxonomy.yaml").read_text())
    classes = sorted(config["classes"], key=lambda c: c["id"])
    results = analyse(frame, *load_models(), classes, args.min_score)
    for _, name, prob, bin_name in results:
        print(f"{name:10s} {prob:.2f} -> {bin_name}")
    print(f"{len(results)} item(s)")
    cv2.imwrite("/content/demo_out.jpg", draw(frame, results))


if __name__ == "__main__":
    main()
