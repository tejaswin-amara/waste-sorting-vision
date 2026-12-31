# WasteSort: garbage separation using OpenCV

Detects litter in images and video, classifies each item and routes it to one of four bins.
Course project for 25CS3112E, Deep Learning with Accelerated Computing, KL University,
Team 9 / Section 10.

> **Research prototype, not recycling or safety advice.** It misses about half of all litter
> on validation data. Do not rely on it to find hazardous waste.

## How it works

```mermaid
flowchart LR
    A[Image or video] --> B[FCOS litter detector]
    B --> C[Box filtering]
    C --> D[ConvNeXt-Tiny classifier]
    D --> E{4-bin router}
    E --> R[Recyclable]
    E --> O[Organic]
    E --> H[Hazardous]
    E --> G[General]
    E -. video .-> T[IoU tracker and line counter]
```

| Bin | Classes |
|---|---|
| Recyclable | plastic, paper, cardboard, metal, glass |
| Organic | organic |
| Hazardous | hazardous (battery evidence only; aerosol rule needs review) |
| General | general, plus low-confidence non-hazardous items |

## Results

All scores are on **validation** data. The test split has not been used.

| End to end (784 litter items) | |
|---|---|
| Litter found | 49.0% |
| Box precision | 50.5% |
| Correct bin when found | 81.2% |
| **Correct bin end to end** | **39.8%** |

The detection cut-off and checkpoints were chosen on this same data, so treat these as
slightly optimistic.

| Current model | Score |
|---|---|
| ConvNeXt-Tiny v2, clean images | accuracy 0.964, macro-F1 0.946 |
| ConvNeXt-Tiny v2, TACO crops | accuracy 0.781, macro-F1 0.549 |
| FCOS detector mAP50, v1 to v2 | 0.435 to 0.470 |

![Full pipeline](docs/images/end_to_end.png)

### Classifier comparison, first round (one seed each)

| Model | Clean F1 | Crop F1 | Crop acc. | RealWaste F1 | ms/image (T4) | Params (M) |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.939 | 0.532 | 0.756 | 0.421 | 13.1 | 4.0 |
| ResNet-50 | 0.945 | 0.504 | 0.739 | 0.440 | 7.6 | 23.5 |
| ConvNeXt-Tiny | 0.945 | 0.527 | 0.781 | 0.477 | 7.3 | 27.8 |
| Swin-T | 0.948 | 0.507 | 0.755 | 0.454 | 14.5 | 27.5 |

Latency covers the model only. RealWaste has not been measured for v2.

![Classifier comparison](docs/images/models.png)

### Later experiments (one seed each)

| Classifier | Clean F1 | Crop F1 | Crop acc. |
|---|---|---|---|
| ConvNeXt-Tiny v2 (used) | 0.946 | 0.549 | 0.781 |
| ConvNeXt V2 Tiny | 0.941 | 0.556 | 0.797 |
| DINOv2 Small | 0.954 | 0.562 | 0.787 |

| Pipeline setting | Correct bin end to end |
|---|---|
| Box rules, no tiling (used) | 39.8% |
| Box rules, 2x2 tiling | 39.2% |
| Plain NMS, no tiling | 37.5% |

![Detector training](docs/images/detector.png)
![Data split](docs/images/data.png)

## Limitations

- About half of the litter is missed.
- **Hazardous:** 0 of 3 hazardous TACO crops were recognised. High battery recall on clean
  images comes from a single source and is not proof of real-world performance.
- Organic classification data also comes from a single source.
- Accuracy drops sharply on a new source (RealWaste).
- Hazardous and organic **detection** are unmeasured. Medical and e-waste are out of scope.
- Video tracking is simple: IDs change in cluttered or moving-camera footage, so counts
  are not validated.

## Run it

Needs an **NVIDIA GPU** and `ffmpeg`. Developed on Google Colab (T4, Python 3.13).
Model weights are not in this repo. The scripts read and write them under
`/content/drive/MyDrive/wastesort`, and demo outputs go to `/content`.

```bash
pip install -r requirements.txt
export PYTHONPATH=.:src
python -m pytest tests -q

git clone https://github.com/pedropro/TACO raw/TACO
git -C raw/TACO checkout 70479ad9adc3
python -m data.download_taco raw/TACO/data

hf download garythung/trashnet dataset-resized.zip --repo-type dataset --local-dir raw/trashnet
python -m zipfile -e raw/trashnet/dataset-resized.zip raw/trashnet
for c in battery biological; do
  hf download kdkd1/waste-garbage-management-dataset --repo-type dataset \
    --include "$c/*" --local-dir raw/kdkd1
done
hf download shahzaibvohra/realwaste --repo-type dataset --local-dir raw/realwaste

python -m data.audit_and_split --trashnet raw/trashnet --taco raw/TACO/data \
  --kdkd1 raw/kdkd1 --realwaste raw/realwaste
python -m wastesort.train_cls --model convnext_tiny
python -m wastesort.train_det
python -m wastesort.eval_e2e
python -m wastesort.pipeline photo.jpg
python -m wastesort.video clip.mp4 --tiles 2 --scene
```

The audit step rewrites the committed split manifest. To reproduce the reported scores,
keep `reports/split_manifest.json` and skip that step.

## Repository layout

| Path | Contents |
|---|---|
| `src/wastesort/` | training, evaluation, image and video pipeline |
| `data/` | download, audit and split scripts |
| `configs/` | class taxonomy and detection cut-off |
| `reports/` | logs, metrics and the split manifest |
| `tests/` | leakage, pipeline and tracker tests |

## Course outcomes

| CO | Topic | Status |
|---|---|---|
| CO1 | System trace and GPU economics | Not done |
| CO2 | ONNX, TensorRT, Triton | Not done |
| CO3 | AMP and checkpoints done; DDP and optimizer comparison pending | Partial |
| CO4 | Architecture comparison | Done on validation, one seed |
| CO5 | Tensor operations and profiler | Not done |
| CO6 | Custom CUDA kernel | Not done |

## Docs

[Data card](docs/04_DATACARD.md) | [Model card](docs/05_MODEL_CARD.md) |
[ADR-0007](docs/architecture/adr/ADR-0007-two-stage-four-bin.md)

## Team

Tejaswin Amara, Sai Ram Pragney Murikipudi, Uppala Vinay Sampath.
Guide: Mrs. Ch. Anitha.

Datasets and pretrained weights keep their own terms.
