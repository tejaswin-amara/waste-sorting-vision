# WasteSort: garbage separation using OpenCV

Detects litter in images and video, classifies each item and routes it to one of four bins.
Course project for 25CS3112E, Deep Learning with Accelerated Computing, KL University,
Team 9 / Section 10. **Status: research prototype, not recycling advice.**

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
    D --> T[IoU tracker and line counter]
```

| Bin | Classes |
|---|---|
| Recyclable | plastic, paper, cardboard, metal, glass |
| Organic | organic |
| Hazardous | hazardous (validated on batteries only) |
| General | general |

## Results
All scores are on **validation** data. The test split has not been used.

| End to end (784 litter items) | |
|---|---|
| Litter found | 49.0% |
| Box precision | 50.5% |
| Correct bin when found | 81.2% |
| **Correct bin end to end** | **39.8%** |

| Current model | Score |
|---|---|
| ConvNeXt-Tiny v2, clean images | accuracy 0.964, macro-F1 0.946 |
| ConvNeXt-Tiny v2, TACO crops | accuracy 0.781, macro-F1 0.549 |
| FCOS detector mAP50, v1 to v2 | 0.435 to 0.470 |

### First-round classifier comparison (one seed each)
| Model | Clean F1 | Crop F1 | Crop acc. | RealWaste F1 | ms/image (T4) | Params (M) |
|---|---|---|---|---|---|---|
| efficientnet_b0 | 0.939 | 0.532 | 0.756 | 0.421 | 13.1 | 4.0 |
| resnet50 | 0.945 | 0.504 | 0.739 | 0.440 | 7.6 | 23.5 |
| convnext_tiny | 0.945 | 0.527 | 0.781 | 0.477 | 7.3 | 27.8 |
| swin_t | 0.948 | 0.507 | 0.755 | 0.454 | 14.5 | 27.5 |

RealWaste scores are from first-round models; v2 has not been measured on it.

![Full pipeline](docs/images/end_to_end.png)
![Classifier comparison](docs/images/models.png)
![Detector training](docs/images/detector.png)
![Data split](docs/images/data.png)

## Experiments
Validation only, one seed each.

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

Sources: `reports/hf_*.log`, `reports/e2e_tiles.json`, `reports/e2e_filter.json`.

## Limitations
- About half of the litter on validation is missed.
- Accuracy drops sharply on a new source (RealWaste).
- Battery and organic classification data come from a single source.
- Hazardous and organic detection are unmeasured. Medical and e-waste are out of scope.

## Run it
Developed on Google Colab (T4, Python 3.13). Model weights are not in this repo, and the
scripts read and write them under `/content/drive/MyDrive/wastesort`.

```bash
pip install -r requirements.txt
export PYTHONPATH=.:src
python -m pytest tests -q
git clone https://github.com/pedropro/TACO raw/TACO
python -m data.download_taco raw/TACO/data
# also place TrashNet, kdkd1 and RealWaste under raw/ (see the data card)
python -m data.audit_and_split --trashnet raw/trashnet --taco raw/TACO/data \
  --kdkd1 raw/kdkd1 --realwaste raw/realwaste
python -m wastesort.train_cls --model convnext_tiny
python -m wastesort.train_det
python -m wastesort.eval_e2e
python -m wastesort.pipeline photo.jpg
python -m wastesort.video clip.mp4 --tiles 2 --scene
```

## Course outcomes
| CO | Topic | Status |
|---|---|---|
| CO1 | System trace and GPU economics | Not done |
| CO2 | ONNX, TensorRT, Triton | Not done |
| CO3 | AMP and checkpoints done; DDP and optimizer comparison | Partial |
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
