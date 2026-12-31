# Data card
| Source | Use | Licence |
|---|---|---|
| pedropro/TACO at 70479ad9adc3 | detection and crops | MIT repo; check per-image terms |
| garythung/trashnet, resized zip | classification | MIT |
| kdkd1/waste-garbage-management-dataset | battery and biological | MIT per card |
| shahzaibvohra/realwaste | out-of-source test only | CC-BY-4.0 |

- 70/15/15 split, seed 42, grouped by TACO batch and 64-bit dHash.
- Manifest and checksum: `reports/split_manifest.json` and `.sha256`.
- Files with identical content but conflicting labels are dropped.
- Object-level disjointness is not guaranteed: there are no object IDs.

![Data split](images/data.png)
