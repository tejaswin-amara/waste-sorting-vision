"""Build the kernel, check it against PyTorch and time it."""
import json
import statistics
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

SIZE = 640
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def reference(img, nh, nw):
    x = img.permute(2, 0, 1).flip(0).float() / 255
    x = F.interpolate(x[None], size=(nh, nw), mode="bilinear", align_corners=False)[0]
    canvas = torch.full((3, SIZE, SIZE), 114 / 255, device=img.device)
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    canvas[:, top:top + nh, left:left + nw] = x
    return (canvas - MEAN.to(img.device)) / STD.to(img.device)


def median_ms(fn):
    times = []
    for i in range(60):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= 10:
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main():
    source = (Path(__file__).parent / "letterbox_norm.cu").read_text()
    ext = load_inline("letterbox_ext",
                      "torch::Tensor letterbox(torch::Tensor img, int size, int nh, int nw);",
                      cuda_sources=source, functions=["letterbox"])
    torch.manual_seed(0)
    rows = []
    for h, w in ((1080, 1920), (720, 1280), (361, 480), (3000, 4000)):
        host = torch.randint(0, 256, (h, w, 3), dtype=torch.uint8)
        img, array = host.cuda(), host.numpy()
        scale = min(SIZE / w, SIZE / h)
        nh, nw = round(h * scale), round(w * scale)
        error = (ext.letterbox(img, SIZE, nh, nw) - reference(img, nh, nw)).abs().max().item()
        rows.append({"resolution": f"{w}x{h}", "parity_max_abs_err": error,
                     "kernel_ms": median_ms(lambda: ext.letterbox(img, SIZE, nh, nw)),
                     "torch_ms": median_ms(lambda: reference(img, nh, nw)),
                     "opencv_resize_only_cpu_ms": median_ms(lambda: cv2.resize(array, (nw, nh)))})
        print(rows[-1], flush=True)
    Path("reports/co6_cuda.json").write_text(json.dumps(rows, indent=1))
    assert all(r["parity_max_abs_err"] < 5e-3 for r in rows), "kernel differs from PyTorch"


if __name__ == "__main__":
    main()
