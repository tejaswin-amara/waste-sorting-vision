"""CO5: broadcasting, decoding, memory layout and autograd safety."""
import torch


def iou_matrix(a, b):
    """All-pairs IoU of [N, 4] and [M, 4] xyxy boxes, by broadcasting."""
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = (bottom_right - top_left).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    return shared / (area_a[:, None] + area_b[None, :] - shared).clamp(min=1e-9)


def iou_loop(a, b):
    """Slow reference for iou_matrix."""
    return torch.tensor([[iou_matrix(x[None], y[None]).item() for y in b] for x in a])


def nms(boxes, scores, threshold=0.5):
    order, kept = scores.argsort(descending=True), []
    while order.numel():
        best, order = order[0], order[1:]
        kept.append(best.item())
        overlap = iou_matrix(boxes[best][None], boxes[order])[0]
        order = order[overlap <= threshold]
    return kept


def decode_ltrb(points, distances):
    """FCOS-style: [N, 2] centres and [N, 4] left, top, right, bottom to xyxy."""
    return torch.cat((points - distances[:, :2], points + distances[:, 2:]), dim=1)


def layout_facts():
    x = torch.arange(24).reshape(2, 3, 4)
    swapped = x.transpose(1, 2)
    try:
        swapped.view(2, 12)
        view_fails = False
    except RuntimeError:
        view_fails = True
    return {"strides": x.stride(), "swapped_strides": swapped.stride(),
            "swapped_contiguous": swapped.is_contiguous(), "view_fails": view_fails,
            "reshape_copies": swapped.reshape(2, 12).data_ptr() != swapped.data_ptr(),
            "view_shares": x.view(2, 12).data_ptr() == x.data_ptr()}


def safe_exp_plus_one(x):
    return x.exp() + 1  # out of place: exp keeps its output for backward


def unsafe_exp_plus_one(x):
    return x.exp().add_(1)  # overwrites what backward needs


def squared_error(pred, target):
    if pred.shape != target.shape:
        raise ValueError(f"shapes differ: {pred.shape} and {target.shape}")
    return (pred - target) ** 2
