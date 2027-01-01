import pytest
import torch
from torchvision.ops import box_iou
from torchvision.ops import nms as reference_nms

from wastesort import tensor_ops as t


def boxes(n, seed):
    rng = torch.Generator().manual_seed(seed)
    corner = torch.rand(n, 2, generator=rng) * 100
    return torch.cat((corner, corner + 1 + torch.rand(n, 2, generator=rng) * 50), 1)


def test_iou_matches_torchvision_and_loop():
    a, b = boxes(20, 0), boxes(15, 1)
    assert torch.allclose(t.iou_matrix(a, b), box_iou(a, b), atol=1e-5)
    assert torch.allclose(t.iou_matrix(a[:4], b[:4]), t.iou_loop(a[:4], b[:4]), atol=1e-6)


def test_nms_matches_torchvision():
    b = boxes(100, 2)
    s = torch.rand(100, generator=torch.Generator().manual_seed(3))
    assert t.nms(b, s) == reference_nms(b, s, 0.5).tolist()


def test_decode():
    out = t.decode_ltrb(torch.tensor([[10.0, 20.0]]), torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert out.tolist() == [[9.0, 18.0, 13.0, 24.0]]


def test_memory_layout():
    facts = t.layout_facts()
    assert facts["swapped_strides"] == (12, 1, 4) and not facts["swapped_contiguous"]
    assert facts["view_fails"] and facts["reshape_copies"] and facts["view_shares"]


def test_in_place_breaks_autograd():
    x = torch.ones(3, requires_grad=True)
    with pytest.raises(RuntimeError):
        t.unsafe_exp_plus_one(x).sum().backward()
    t.safe_exp_plus_one(x).sum().backward()
    assert torch.allclose(x.grad, torch.ones(3).exp())


def test_silent_broadcasting_is_blocked():
    pred, target = torch.zeros(4, 1), torch.zeros(4)
    assert (pred - target).shape == (4, 4)
    with pytest.raises(ValueError):
        t.squared_error(pred, target)
