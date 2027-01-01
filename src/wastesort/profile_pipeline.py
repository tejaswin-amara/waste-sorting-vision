"""Per-crop CPU preprocessing (before) against batched GPU roi_align (after)."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler
from torchvision.ops import roi_align
from torchvision.transforms.functional import normalize, pil_to_tensor

from wastesort.train_cls import EVAL_TF, padded


def before(image, boxes):
    return torch.stack([EVAL_TF(image.crop(padded(b, *image.size))) for b in boxes]).cuda()


def after(image, boxes):
    frame = pil_to_tensor(image).cuda().float() / 255
    rois = torch.tensor([[0, *padded(b, *image.size)] for b in boxes],
                        dtype=torch.float32, device="cuda")
    crops = roi_align(frame[None], rois, 224, aligned=True)
    return normalize(crops, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


@torch.inference_mode()
def measure(name, prepare, model, image, boxes):
    times = []
    for i in range(40):
        torch.cuda.synchronize()
        start = time.perf_counter()
        pred = model(prepare(image, boxes)).argmax(1)
        torch.cuda.synchronize()
        if i >= 10:
            times.append((time.perf_counter() - start) * 1000)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=1, warmup=1, active=2, repeat=1),
                 on_trace_ready=tensorboard_trace_handler(f"reports/profile/{name}"),
                 record_shapes=True, profile_memory=True) as prof:
        for _ in range(4):
            model(prepare(image, boxes))
            prof.step()
    print(name, prof.key_averages().table(sort_by="self_device_time_total", row_limit=8))
    return statistics.median(times), pred.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    model = torchvision.models.get_model("convnext_tiny", num_classes=8)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.cuda().eval()
    image = Image.open(args.image).convert("RGB")
    w, h = image.size
    boxes = [(x * w // 5, y * h // 4, (x + 1) * w // 5, (y + 1) * h // 4)
             for x in range(5) for y in range(4)]
    old_ms, old = measure("before", before, model, image, boxes)
    new_ms, new = measure("after", after, model, image, boxes)
    report = {"crops": len(boxes), "before_ms": old_ms, "after_ms": new_ms,
              "same_prediction": (old == new).float().mean().item()}
    Path("reports/co5_profile.json").write_text(json.dumps(report, indent=1))
    print(report)


if __name__ == "__main__":
    main()
