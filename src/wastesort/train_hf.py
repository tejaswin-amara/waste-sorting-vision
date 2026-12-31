# DRAFT — UNTESTED
"""Run the train_cls loop with a Hugging Face backbone."""
import argparse
from pathlib import Path

from torch import nn
from transformers import AutoModelForImageClassification

from wastesort import train_cls as base

# repo and learning rate
MODELS = {"convnextv2_tiny": ("facebook/convnextv2-tiny-22k-224", 3e-4),
          "dinov2_small": ("facebook/dinov2-small", 3e-5)}


class Logits(nn.Module):
    def __init__(self, repo, classes):
        super().__init__()
        self.net = AutoModelForImageClassification.from_pretrained(
            repo, num_labels=classes, ignore_mismatched_sizes=True)

    def forward(self, x):
        return self.net(pixel_values=x).logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--limit", type=int, default=0)
    cli = parser.parse_args()
    repo, base.LR["adamw"] = MODELS[cli.model]
    args = argparse.Namespace(
        model=cli.model, opt="adamw", epochs=12, batch=64, accum=1, limit=cli.limit,
        runs=Path("/content/drive/MyDrive/wastesort/runs_hf"))
    base.parse_args = lambda: args
    base.build_model = lambda name, classes: Logits(repo, classes)
    base.main()


if __name__ == "__main__":
    main()
