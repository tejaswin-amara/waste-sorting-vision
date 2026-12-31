from wastesort.video import Tracker


def item(x):
    return {"box": [x, 0, x + 40, 40], "name": "glass", "bin": "BIN_RECYCLABLE", "prob": 0.9}


def test_item_crossing_back_and_forth_counts_once():
    tracker = Tracker(line=100, axis="x")
    for x in (50, 65, 80, 95, 80, 65, 80, 95):
        tracker.update([item(x)])
    assert tracker.crossed == {"BIN_RECYCLABLE": 1}
    assert len(tracker.seen_items) == 1


def test_still_item_is_seen_but_not_crossed():
    tracker = Tracker(line=100, axis="x")
    for _ in range(5):
        tracker.update([item(10)])
    assert not tracker.crossed and len(tracker.seen_items) == 1
