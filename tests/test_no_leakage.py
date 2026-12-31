# DRAFT — UNTESTED
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.audit_and_split import (audit, build_manifest, class_folders, collect_taco,
                                  drop_exact, fingerprint, leaks, load_taxonomy,
                                  map_label, realwaste_label, record)
from data.make_calib_set import select


def picture(path, seed, quality=95):
    grid = np.random.default_rng(seed).integers(0, 256, (8, 9), dtype=np.uint8)
    image = Image.fromarray(grid).resize((90, 80), Image.Resampling.NEAREST)
    image.convert("RGB").save(path, quality=quality)
    return path


@pytest.fixture
def records(tmp_path):
    out = []
    for offset, label in ((0, "glass"), (100, "metal")):
        out += [record(picture(tmp_path / f"{label}{i}.jpg", offset + i), 
                       tmp_path, "trashnet", [label]) for i in range(20)]
    near = picture(tmp_path / "near.jpg", 0, quality=90)
    out.append(record(near, tmp_path, "trashnet", ["glass"]))
    out += [record(picture(tmp_path / f"Glass_{i}.jpg", 500 + i),
                   tmp_path, "realwaste", ["glass"]) for i in range(3)]
    return out


def test_unmapped_label_fails():
    with pytest.raises(ValueError, match="unmapped"):
        map_label({"taco": {}}, "taco", "Mystery item")


def test_realwaste_label():
    assert realwaste_label(Path("Food Organics_12.jpg")) == "Food Organics"


def test_split_is_leak_free_and_deterministic(records):
    first, second = build_manifest(records), build_manifest(records)
    assert first == second
    assert leaks(first["records"]) == []
    seen = {(r["split"], r["labels"][0]) for r in first["records"]}
    assert {(s, c) for s in ("train", "val", "test") for c in ("glass", "metal")} <= seen


def test_near_duplicate_shares_split(records):
    rows = {r["rel"]: r for r in build_manifest(records)["records"]}
    assert rows["trashnet/near.jpg"]["split"] == rows["trashnet/glass0.jpg"]["split"]


def test_leak_detector_catches_planted_leak(records):
    rows = build_manifest(records)["records"]
    near = next(r for r in rows if r["rel"] == "trashnet/near.jpg")
    near["split"] = "test" if near["split"] != "test" else "val"
    assert leaks(rows)


def test_ood_never_enters_training(records):
    rows = build_manifest(records)["records"]
    assert {r["split"] for r in rows if r["source"] == "realwaste"} == {"ood"}


def test_conflicting_duplicates_are_dropped(tmp_path, records):
    copy = tmp_path / "copy.jpg"
    shutil.copyfile(tmp_path / "glass1.jpg", copy)
    records.append(record(copy, tmp_path, "trashnet", ["metal"]))
    found = build_manifest(records)["audit"]["conflicting_duplicates"]
    assert found == ["trashnet/copy.jpg", "trashnet/glass1.jpg"]


def test_taco_path_traversal_rejected(tmp_path):
    coco = {"categories": [], "annotations": [],
            "images": [{"id": 1, "file_name": "../secret.jpg"}]}
    (tmp_path / "annotations.json").write_text(json.dumps(coco))
    with pytest.raises(ValueError, match="escapes"):
        collect_taco(tmp_path.resolve(), {})


def test_calibration_uses_train_only(records):
    rows = build_manifest(records)["records"]
    train = {r["rel"] for r in rows if r["split"] == "train"}
    chosen = select(rows, "cls", 10)
    assert len(chosen) == 10 and set(chosen) <= train


def test_missing_and_corrupt_are_separate(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    rows = [record(p, tmp_path, "trashnet", ["glass"])
            for p in (bad, tmp_path / "gone.jpg")]
    assert audit(rows) == ([], ["trashnet/gone.jpg"], ["trashnet/bad.jpg"])


def test_hidden_folders_skipped(tmp_path):
    for name in ("glass", ".ipynb_checkpoints"):
        (tmp_path / "dataset-resized" / name).mkdir(parents=True)
    assert [p.name for p in class_folders(tmp_path)] == ["glass"]


def test_exif_rotation_applied(tmp_path):
    upright = picture(tmp_path / "up.jpg", 7)
    exif = Image.Exif()
    exif[0x0112] = 6
    with Image.open(upright) as image:
        image.transpose(Image.Transpose.ROTATE_90).save(
            tmp_path / "turned.jpg", quality=95, exif=exif)
    diff = fingerprint(upright)[1] ^ fingerprint(tmp_path / "turned.jpg")[1]
    assert diff.bit_count() <= 4


def test_duplicate_keeps_training_copy():
    rows = [{"rel": rel, "source": rel.split("/")[0], "labels": ["glass"], "sha256": "x"}
            for rel in ("trashnet/b.jpg", "realwaste/a.jpg", "trashnet/a.jpg")]
    assert [r["rel"] for r in drop_exact(rows)[0]] == ["trashnet/a.jpg"]


def test_taxonomy_covers_taco_map():
    mapping = Path("raw/TACO/detector/taco_config/map_1.csv")
    if not mapping.exists():
        pytest.skip("TACO not cloned")
    lookup = load_taxonomy("configs/taxonomy.yaml")
    for line in mapping.read_text().splitlines():
        map_label(lookup, "taco", line.split(",")[0])
