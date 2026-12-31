# DRAFT — UNTESTED
"""Run the litter pipeline on a video with tracking and single-count line crossing."""
import argparse
import json
import subprocess
import time
from collections import Counter

import cv2
import torch
from PIL import Image
from torchvision.ops import box_iou

from wastesort.pipeline import THRESHOLDS, Pipeline


class Tracker:
    """Greedy IoU tracker. Each item is counted at most once."""
    # ponytail: loses fast or hidden items, upgrade to ByteTrack when IDs keep changing

    def __init__(self, line, axis, iou=0.3, patience=10):
        self.line, self.axis, self.iou, self.patience = line, axis, iou, patience
        self.tracks, self.seen_items, self.crossed, self.next_id = [], [], Counter(), 1

    def _side(self, box):
        low = 0 if self.axis == "x" else 1
        return (box[low] + box[low + 2]) / 2 >= self.line

    def _update(self, track, item):
        track["votes"][item["name"], item["bin"]] += item["prob"]
        track["seen"] += 1
        track["missed"] = 0
        if track["seen"] == 3:
            self.seen_items.append(track)
        if self._side(track["box"]) != self._side(item["box"]) and not track["counted"]:
            track["counted"] = True
            self.crossed[label_of(track)[1]] += 1
        track["box"] = item["box"]

    def update(self, items):
        matched, free = set(), set(range(len(items)))
        if self.tracks and items:
            iou = box_iou(torch.tensor([t["box"] for t in self.tracks], dtype=torch.float32),
                          torch.tensor([i["box"] for i in items], dtype=torch.float32))
            while iou.max() >= self.iou:
                t, i = divmod(int(iou.argmax()), iou.shape[1])
                self._update(self.tracks[t], items[i])
                matched.add(t)
                free.discard(i)
                iou[t], iou[:, i] = 0, 0
        for index, track in enumerate(self.tracks):
            if index not in matched:
                track["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] <= self.patience]
        for i in sorted(free):
            track = {"id": self.next_id, "box": items[i]["box"], "votes": Counter(),
                     "seen": 0, "missed": 0, "counted": False}
            self._update(track, items[i])
            self.tracks.append(track)
            self.next_id += 1


def label_of(track):
    """Class and bin with the most confidence across all frames so far."""
    return track["votes"].most_common(1)[0][0]


COLORS = {"BIN_RECYCLABLE": (0, 200, 0), "BIN_ORGANIC": (0, 140, 255),
          "BIN_HAZARDOUS": (0, 0, 255), "BIN_GENERAL": (200, 200, 200)}


def draw(frame, tracker, scene=False):
    height, width = frame.shape[:2]
    thick = max(2, width // 600)
    line = int(tracker.line)
    ends = ((line, 0), (line, height)) if tracker.axis == "x" else ((0, line), (width, line))
    if not scene:
        cv2.line(frame, *ends, (255, 160, 0), thick)
    for track in tracker.tracks:
        if track["missed"] or track["seen"] < 2:
            continue
        name, bin_name = label_of(track)
        x1, y1, x2, y2 = track["box"]
        color = COLORS[bin_name]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        if not scene or bin_name != "BIN_GENERAL":
            cv2.putText(frame, name, (x1, max(y1 - 6, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35 * thick, color, thick)
    text = "Crossed: " + (", ".join(f"{k[4:]} {v}" for k, v in tracker.crossed.items()) or "0")
    if scene:
        now = Counter(label_of(t)[1] for t in tracker.tracks
                      if not t["missed"] and t["seen"] > 1)
        text = "In view: " + (", ".join(f"{k[4:]} {v}" for k, v in now.items()) or "0")
    cv2.putText(frame, text, (10, 18 * thick), cv2.FONT_HERSHEY_SIMPLEX,
                0.4 * thick, (255, 160, 0), thick)
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--every", type=int, default=2, help="detect on every Nth frame")
    p.add_argument("--axis", choices=("x", "y"), default="x", help="x: vertical line")
    p.add_argument("--line", type=float, default=0.5, help="line position, 0 to 1")
    p.add_argument("--tiles", type=int, default=1, help="2 adds 4 zoomed tiles")
    p.add_argument("--score", type=float, help="override the detection cut-off")
    p.add_argument("--scene", action="store_true", help="count items in view, no line")
    p.add_argument("--v1", action="store_true", help="use the first trained models")
    args = p.parse_args()
    source = cv2.VideoCapture(args.video)
    ok, frame = source.read()
    if not ok:
        raise SystemExit("could not read the video")
    fps = source.get(cv2.CAP_PROP_FPS) or 30
    height, width = frame.shape[:2]
    pipeline = (Pipeline("runs_det/fcos", "runs_b64/convnext_tiny_adamw") if args.v1
                else Pipeline())
    cut = json.loads(THRESHOLDS.read_text())["det_score"] if THRESHOLDS.exists() else 0.4
    cut = args.score or cut
    tracker = Tracker(args.line * (width if args.axis == "x" else height), args.axis)
    raw = "/content/video_raw.mp4"
    writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    count, start = 0, time.perf_counter()
    while ok:
        if count % args.every == 0:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            boxes, _ = pipeline.select(*pipeline.detect_tiled(image, args.tiles), cut)
            tracker.update(pipeline.classify(image, boxes))
        writer.write(draw(frame, tracker, args.scene))
        count += 1
        if count % 25 == 0:
            print(count, 'frames done', flush=True)
        ok, frame = source.read()
    seconds = time.perf_counter() - start
    source.release()
    writer.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "/content/video_out.mp4"], check=True)
    items = Counter(label_of(t)[1] for t in tracker.seen_items)
    print(json.dumps({"frames": count, "frames_per_second": round(count / seconds, 1),
                      "items_seen": dict(items), "items_crossed_line": dict(tracker.crossed)},
                     indent=1))


if __name__ == "__main__":
    main()
