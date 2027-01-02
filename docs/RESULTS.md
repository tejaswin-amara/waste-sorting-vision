# Latest results

Validation only; the test split is unused.

## Detector with extra boxed data
mAP50 0.495 (v2: 0.470), mAP50-95 0.343.

Correct bin end to end: 37.1% (v2: 39.8%).

## Optimizers (one seed)
| Optimizer | Clean F1 | Crop F1 | Crop acc. |
|---|---|---|---|
| AdamW | 0.946 | 0.549 | 0.781 |
| SGD | 0.932 | 0.457 | 0.704 |
