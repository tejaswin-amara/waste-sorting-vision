# DRAFT — UNTESTED
"""Compare the custom box rules with plain NMS, end to end on TACO val."""
import json

from torchvision.ops import nms

from wastesort import pipeline as p
from wastesort.eval_e2e import match, open_image, val_items


def evaluate(pipe, items, raw):
    total = sum(len(truth) for _, truth in items)
    best = None
    for step in range(3, 15):
        chosen = [pipe.select(*r, step * 0.05)[0] for r in raw]
        hits = sum(len(match(b, t)) for b, (_, t) in zip(chosen, items))
        f1 = 2 * hits / max(sum(len(b) for b in chosen) + total, 1)
        if best is None or f1 > best[0]:
            best = (f1, step * 0.05, chosen, hits)
    f1, cut, chosen, hits = best
    right = 0
    for boxes, (name, truth) in zip(chosen, items):
        results = pipe.classify(open_image(name), boxes)
        right += sum(results[i]["bin"] == truth[j][1] for i, j in match(boxes, truth))
    return {"det_score": round(cut, 2), "f1": f1, "recall": hits / total,
            "end_to_end_correct_bin": right / total}


def main():
    pipe = p.Pipeline()
    items = val_items({c["name"]: c["bin"] for c in pipe.classes})
    raw = [pipe.detect(open_image(name)) for name, _ in items]
    filters = {"box_rules": p.keep_indices,
               "plain_nms": lambda boxes, scores: nms(boxes, scores, 0.5).tolist()}
    rows = {}
    for name, keep in filters.items():
        p.keep_indices = keep
        rows[name] = evaluate(pipe, items, raw)
    print(json.dumps(rows, indent=1))
    (p.DRIVE / "reports" / "e2e_filter.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
