# DRAFT — UNTESTED
"""demo.py with duplicate-box removal and numbered labels."""
import cv2
import torch
from torchvision.ops import nms

from wastesort import demo

load_raw = demo.load_models


def keep_indices(boxes, scores, iou=0.4, inside=0.8):
    kept = []
    for i in nms(boxes, scores, iou).tolist():
        area = (boxes[i, 2:] - boxes[i, :2]).prod()
        nested = False
        for j in kept:
            corner = torch.maximum(boxes[i, :2], boxes[j, :2])
            far = torch.minimum(boxes[i, 2:], boxes[j, 2:])
            overlap = (far - corner).clamp(min=0).prod()
            smaller = torch.minimum(area, (boxes[j, 2:] - boxes[j, :2]).prod())
            nested = nested or bool(overlap / smaller.clamp(min=1) > inside)
        if not nested:
            # ponytail: can hide a small item lying on a big one, upgrade to masks
            kept.append(i)
    return kept


def load_filtered():
    det, cls = load_raw()

    def detect(images):
        out = det(images)[0]
        index = keep_indices(out["boxes"].float(), out["scores"].float())
        return [{key: value[index] for key, value in out.items()}]

    return detect, cls


def draw(frame, results):
    thick = max(2, frame.shape[1] // 500)
    for number, (box, name, prob, bin_name) in enumerate(results, 1):
        x1, y1, x2, y2 = box
        color = (0, 0, 255) if bin_name == "BIN_HAZARDOUS" else (0, 160, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        cv2.putText(frame, str(number), (x1 + 4, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2)
        print(f"#{number}: {name} {prob:.2f} -> {bin_name}")
    return frame


demo.load_models, demo.draw = load_filtered, draw
demo.main()
