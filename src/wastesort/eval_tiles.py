# DRAFT — UNTESTED
"""Compare whole-frame and tiled detection end to end on TACO val."""
import json

from wastesort.eval_e2e import match, open_image, val_items
from wastesort.pipeline import DRIVE, Pipeline


def evaluate(pipeline, items, tiles):
    raw = [pipeline.detect_tiled(open_image(name), tiles) for name, _ in items]
    total = sum(len(truth) for _, truth in items)
    best = None
    for step in range(3, 15):
        chosen = [pipeline.select(*r, step * 0.05)[0] for r in raw]
        hits = sum(len(match(b, t)) for b, (_, t) in zip(chosen, items))
        shown = sum(len(b) for b in chosen)
        f1 = 2 * hits / max(shown + total, 1)
        if best is None or f1 > best[0]:
            best = (f1, step * 0.05, chosen, hits, shown)
    f1, cut, chosen, hits, shown = best
    right = 0
    for boxes, (name, truth) in zip(chosen, items):
        results = pipeline.classify(open_image(name), boxes)
        right += sum(results[i]["bin"] == truth[j][1] for i, j in match(boxes, truth))
    return {"tiles": tiles, "det_score": round(cut, 2), "precision": hits / max(shown, 1),
            "recall": hits / total, "f1": f1, "end_to_end_correct_bin": right / total}


def main():
    pipeline = Pipeline()
    items = val_items({c["name"]: c["bin"] for c in pipeline.classes})
    rows = [evaluate(pipeline, items, tiles) for tiles in (1, 2)]
    print(json.dumps(rows, indent=1))
    (DRIVE / "reports" / "e2e_tiles.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
