"""Export the classifier to ONNX and compare ONNX Runtime with PyTorch."""
import argparse
import json
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
import torchvision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", default="classifier.onnx")
    args = parser.parse_args()
    model = torchvision.models.get_model("convnext_tiny", num_classes=8)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    torch.onnx.export(model, (torch.randn(2, 3, 224, 224),), args.out, dynamo=True,
                      input_names=["image"], output_names=["logits"],
                      dynamic_shapes=({0: torch.export.Dim.DYNAMIC},))
    onnx.checker.check_model(args.out)
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    errors = {}
    for batch in (1, 4, 8):
        x = torch.randn(batch, 3, 224, 224)
        with torch.inference_mode():
            want = model(x)
        got = torch.from_numpy(session.run(None, {"image": x.numpy()})[0])
        errors[batch] = (want - got).abs().max().item()
    print(errors)
    Path("reports/co2_parity.json").write_text(json.dumps(errors, indent=1))
    assert max(errors.values()) < 1e-3, "ONNX output differs from PyTorch"


if __name__ == "__main__":
    main()
