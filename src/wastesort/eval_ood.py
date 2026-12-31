# DRAFT — UNTESTED
"""Zero-shot RealWaste evaluation of the four trained classifiers."""
import hashlib
import json
from pathlib import Path

import torch
import torchvision
import yaml
from torch.utils.data import DataLoader

from data.make_calib_set import load_manifest
from wastesort.train_cls import EVAL_TF, Waste, scores

DRIVE = Path("/content/drive/MyDrive/wastesort")


def ood_samples(ids):
    manifest, _ = load_manifest(Path("reports/split_manifest.json"))
    samples = []
    for row in manifest["records"]:
        if row["split"] != "ood":
            continue
        path = Path("raw") / row["rel"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit(f"differs from manifest: {path}")
        samples.append({"path": str(path), "label": ids[row["labels"][0]]})
    return samples


@torch.inference_mode()
def predict(name, loader):
    model = torchvision.models.get_model(name, num_classes=8)
    weights = DRIVE / "runs_b64" / f"{name}_adamw" / "best.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.cuda().eval()
    preds, true = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            preds.append(model(x.cuda()).argmax(1).cpu())
        true.append(y)
    return torch.cat(preds), torch.cat(true)


def main():
    config = yaml.safe_load(Path("configs/taxonomy.yaml").read_text())
    names = [c["name"] for c in sorted(config["classes"], key=lambda c: c["id"])]
    samples = ood_samples({name: i for i, name in enumerate(names)})
    loader = DataLoader(Waste(samples, EVAL_TF), 64, num_workers=2)
    rows = {}
    for name in ("efficientnet_b0", "resnet50", "convnext_tiny", "swin_t"):
        rows[name] = scores(*predict(name, loader), names)
        result = rows[name]
        print(f"{name}: n={result['n']} acc={result['accuracy']:.3f} "
              f"macro_f1={result['macro_f1']:.3f}")
        print("  " + "  ".join(f"{k}={v:.2f}" for k, v in result["recall"].items()
                             if v is not None))
    (DRIVE / "reports" / "cls_ood.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
