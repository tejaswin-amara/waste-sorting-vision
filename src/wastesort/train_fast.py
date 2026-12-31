# DRAFT — UNTESTED
"""train_cls with decoded images cached in RAM and a busier data loader."""
import os
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from wastesort import train_cls as base

CACHE = {}


def decode(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    rgb.thumbnail((1024, 1024))  # ponytail: RAM guard, only shrinks very large images
    return rgb


class Cached(base.Waste):
    def __init__(self, samples, transform):
        super().__init__(samples, transform)
        new = [s["path"] for s in samples if s["path"] not in CACHE]
        with ThreadPoolExecutor(8) as pool:
            CACHE.update(zip(new, pool.map(decode, new)))
        print(f"cached {len(CACHE)} images", flush=True)

    def __getitem__(self, index):
        item = self.samples[index]
        return self.transform(CACHE[item["path"]]), item["label"]


def loader(dataset, batch, **options):
    options.update(num_workers=os.cpu_count(), pin_memory=True,
                   persistent_workers=True, prefetch_factor=4)
    return DataLoader(dataset, batch, **options)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    base.Waste, base.DataLoader = Cached, loader
    base.main()
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
