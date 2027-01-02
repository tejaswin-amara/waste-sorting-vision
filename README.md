<div align="center">

<img src="assets/readme/wastesort-hero.svg" alt="WasteSort pipeline from image to four bins" width="100%">

# WasteSort

### Garbage Separation Using OpenCV · Detect, classify and route litter

![Course](https://img.shields.io/badge/COURSE-25CS3112E-76B900?style=for-the-badge)
![Team](https://img.shields.io/badge/TEAM_9-SECTION_10-172554?style=for-the-badge)
![Status](https://img.shields.io/badge/STATUS-RESEARCH_PROTOTYPE-0F766E?style=for-the-badge)
![Correct bin](https://img.shields.io/badge/END_TO_END_(VAL)-41.8%25-0284C7?style=for-the-badge)

[How it works](#how-it-works) · [Results](#results) · [Run it](#run-it) · [Limitations](#limitations) · [Course outcomes](#course-outcomes)

</div>

---

> [!WARNING]
> This is not recycling or safety advice. The system misses about half of all litter on
> validation data. Do not rely on it to find hazardous waste.

## Project at a glance

| Detail | Detail |
| :--- | :--- |
| **Institution** | K L Deemed to be University |
| **Course** | Deep Learning with Accelerated Computing (`25CS3112E`), 2026–2027 |
| **Team** | Tejaswin Amara, Sai Ram Pragney Murikipudi, Uppala Vinay Sampath |
| **Guide** | Mrs. Ch. Anitha |
| **Stack** | PyTorch, torchvision, OpenCV, Hugging Face |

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
| :--- | :--- |
| 🟢 Recyclable | plastic, paper, cardboard, metal, glass |
| 🟠 Organic | organic |
| 🔴 Hazardous | hazardous (battery evidence only; aerosol rule needs review) |
| ⚪ General | general, plus low-confidence non-hazardous items |

## Results

All scores are on **validation** data. The test split has not been used.

| End to end (784 litter items) | Score |
| :--- | :---: |
| Litter found | 50.4% |
| Box precision | 52.5% |
| Correct bin when found | 83.0% |
| **Correct bin end to end** | **41.8%** |

The detection cut-off and checkpoints were chosen on this same data, so treat these as
slightly optimistic.

| Current model | Score |
| :--- | :--- |
| ConvNeXt-Tiny v2, clean images | accuracy 0.964, macro-F1 0.946 |
| ConvNeXt-Tiny v2, TACO crops | accuracy 0.781, macro-F1 0.549 |
| FCOS detector mAP50, v1 to v2 | 0.435 to 0.470, then 0.495 with extra data |

![Full pipeline](docs/images/end_to_end.png)

<details>
<summary><b>Classifier comparison (first round, one seed each)</b></summary>

| Model | Clean F1 | Crop F1 | Crop acc. | RealWaste F1 | ms/image (T4) | Params (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| EfficientNet-B0 | 0.939 | 0.532 | 0.756 | 0.421 | 13.1 | 4.0 |
| ResNet-50 | 0.945 | 0.504 | 0.739 | 0.440 | 7.6 | 23.5 |
| ConvNeXt-Tiny | 0.945 | 0.527 | 0.781 | 0.477 | 7.3 | 27.8 |
| Swin-T | 0.948 | 0.507 | 0.755 | 0.454 | 14.5 | 27.5 |

Latency covers the model only. RealWaste has not been measured for v2.

![Classifier comparison](docs/images/models.png)

</details>

<details>
<summary><b>Later experiments (one seed each)</b></summary>

| Classifier | Clean F1 | Crop F1 | Crop acc. |
| :--- | :---: | :---: | :---: |
| ConvNeXt-Tiny v2 (used) | 0.946 | 0.549 | 0.781 |
| ConvNeXt V2 Tiny | 0.941 | 0.556 | 0.797 |
| DINOv2 Small | 0.954 | 0.562 | 0.787 |

| Pipeline setting | Correct bin end to end |
| :--- | :---: |
| Box rules, no tiling (used) | 39.8% |
| Box rules, 2x2 tiling | 39.2% |
| Plain NMS, no tiling | 37.5% |

</details>

<details>
<summary><b>Training curve and data split</b></summary>

![Detector training](docs/images/detector.png)
![Data split](docs/images/data.png)

</details>

## Data

| Source | Use | Licence |
| :--- | :--- | :--- |
| [TACO](https://github.com/pedropro/TACO) | detection and crops | MIT repo; check per-image terms |
| [TrashNet](https://huggingface.co/datasets/garythung/trashnet) | classification | MIT |
| [kdkd1 waste dataset](https://huggingface.co/datasets/kdkd1/waste-garbage-management-dataset) | battery and organic | MIT per card |
| [RealWaste](https://huggingface.co/datasets/shahzaibvohra/realwaste) | out-of-source test only | CC-BY-4.0 |

## Limitations

- About half of the litter is missed.
- **Hazardous:** 0 of 3 hazardous TACO crops were recognised. High battery recall on clean
  images comes from a single source and is not proof of real-world performance.
- Organic classification data also comes from a single source.
- Accuracy drops sharply on a new source (RealWaste).
- Hazardous and organic **detection** are unmeasured. Medical and e-waste are out of scope.
- Video tracking is simple: IDs change in cluttered or moving-camera footage.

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

python -m wastesort.train_cls --model convnext_tiny
python -m wastesort.train_det
python -m wastesort.eval_e2e
python -m wastesort.pipeline photo.jpg
python -m wastesort.video clip.mp4 --tiles 2 --scene
```

The committed `reports/split_manifest.json` fixes the split. Running
`data.audit_and_split` rewrites it.

## Course outcomes

| CO | Topic | Status |
| :---: | :--- | :--- |
| CO1 | System trace and GPU economics | Partial: PyTorch path measured; no Triton/TensorRT |
| CO2 | ONNX, TensorRT, Triton | Partial: ONNX parity and FP16 done |
| CO3 | Training and DDP | Partial: AMP and resume done; optimizer runs and DDP pending |
| CO4 | Architecture comparison | Done on validation, one seed |
| CO5 | Tensor operations and profiler | Demos, tests and profiler before/after done; faster path not adopted |
| CO6 | Custom CUDA kernel | Partial: kernel verified; Nsight pending |

Course reference: [DLAC course repository](https://github.com/tejaswin-amara/KLH_CSIT_2026-27_DLAC_S10).

## Repository structure

```text
.
├── assets/readme/      banner
├── configs/            class taxonomy and detection cut-off
├── data/               download, audit and split scripts
├── docs/               data card, model card, ADR, charts
├── reports/            logs, metrics and split manifest
├── src/wastesort/      training, evaluation, image and video pipeline
├── tests/              leakage, pipeline and tracker tests
└── requirements.txt
```

## Documentation

[Data card](docs/04_DATACARD.md) · [Model card](docs/05_MODEL_CARD.md) ·
[ADR-0007](docs/architecture/adr/ADR-0007-two-stage-four-bin.md)

---

<div align="center">

**WasteSort · 25CS3112E · Team 9**

Datasets and pretrained weights keep their own terms. [Back to top](#wastesort)

</div>

## Engineering docs
[Request trace](docs/architecture_trace.md) | [GPU economics](docs/gpu_economics.md) | [Stress test](docs/STRESS_TEST.md) | [Responsibility](docs/responsibility_spec.md) | [Plan](docs/PLAN.md)

## Website
`web/` is a FastAPI app for Vercel (root directory `web`). It runs both models with ONNX Runtime on CPU, downloading them from the `weights-v1` release on first use. It analyses photos only, not video. Known problem: ordinary containers and bags are sometimes labelled organic.

The website runs an ONNX version at cut-off 0.3: 37.9% correct bin end to end on validation (47.3% found, 52.0% precision). Headline figures above are for the PyTorch pipeline.
