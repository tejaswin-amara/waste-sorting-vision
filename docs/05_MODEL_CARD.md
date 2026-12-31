# Model card
**Use:** educational demo of litter detection and bin suggestion.
**Not for:** real hazardous-waste handling or municipal sorting decisions.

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

**Known risks:** missed hazardous items, single-source battery and organic data,
thresholds chosen on validation data, weak results on new sources.
