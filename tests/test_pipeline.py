# DRAFT — UNTESTED
import random

import torch

from wastesort.eval_e2e import match
from wastesort.pipeline import keep_indices, route
from wastesort.train_cls import padded, scores
from wastesort.train_det import zoom


def test_group_box_is_dropped():
    boxes = torch.tensor([[0., 0, 100, 100], [0, 0, 45, 45], [55, 55, 100, 100]])
    assert keep_indices(boxes, torch.tensor([.9, .8, .7])) == [1, 2]


def test_small_part_does_not_replace_item():
    boxes = torch.tensor([[0., 0, 100, 100], [0, 0, 20, 20]])
    assert keep_indices(boxes, torch.tensor([.9, .8])) == [0]


def test_hazardous_is_never_downgraded():
    assert route({"name": "hazardous", "bin": "BIN_HAZARDOUS"}, 0.2) == "BIN_HAZARDOUS"
    assert route({"name": "glass", "bin": "BIN_RECYCLABLE"}, 0.2) == "BIN_GENERAL"


def test_padding_stays_inside_image():
    assert padded((10, 10, 110, 60), 112, 100) == (0, 5, 112, 65)


def test_zoom_keeps_boxes_inside():
    random.seed(0)
    for _ in range(50):
        x, boxes = zoom(torch.zeros(3, 80, 120), torch.tensor([[10., 10, 60, 50]]))
        assert (boxes >= 0).all()
        assert (boxes[:, 2] <= x.shape[2]).all() and (boxes[:, 3] <= x.shape[1]).all()


def test_each_truth_box_matches_once():
    boxes = torch.tensor([[0., 0, 10, 10], [0, 0, 10, 10]])
    assert match(boxes, [([0, 0, 10, 10], "BIN_GENERAL")]) == [(0, 0)]


def test_scores_ignore_tiny_classes():
    true = torch.tensor([0] * 10 + [1])
    result = scores(torch.zeros(11, dtype=torch.long), true, ["a", "b"])
    assert result["macro_f1_10"] > result["macro_f1"]
